import os
import sys
import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from openai import OpenAI
import openai
import aiohttp
from dotenv import load_dotenv

load_dotenv()

# Config: set these environment variables or edit defaults
MCP_SERVER_BASE = os.getenv("MCP_SERVER_BASE", "http://localhost:8000")
LLM_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_MODEL = os.getenv("OPENROUTER_MODEL")
ITERATION_LIMIT = int(os.getenv("ITERATION_LIMIT", "12"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("dynamic-mcp-client")


@dataclass
class ToolMeta:
    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    call_id: str
    tool: str
    input: Dict[str, Any]
    output: Any
    error: Optional[str] = None
    ts: float = field(default_factory=time.time)


class MCPHTTPClient:
    """
    Simple HTTP client for MCP server.
    Expect endpoints:
      GET  {base}/tools           -> returns {"tools": [...metadata...]}
      POST {base}/tools/{tool_name}  -> call tool with JSON body
    Adjust URLs if your MCP server differs.
    """

    def __init__(
        self,
        base_url: str = MCP_SERVER_BASE,
        session: Optional[aiohttp.ClientSession] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._session = session or aiohttp.ClientSession()

    async def close(self):
        await self._session.close()

    async def list_tools(self) -> List[ToolMeta]:
        url = f"{self.base_url}/tools"
        async with self._session.get(url, timeout=30) as resp:
            resp.raise_for_status()
            body = await resp.json()
            tools = body.get("tools", [])
            return [
                ToolMeta(
                    name=t.get("name"),
                    description=t.get("description", ""),
                    input_schema=t.get("inputSchema", {}),
                )
                for t in tools
            ]

    async def call_tool(
        self, tool_name: str, params: Dict[str, Any], timeout: int = 120
    ):
        url = f"{self.base_url}/tools/{tool_name}"
        headers = {"Content-Type": "application/json"}
        async with self._session.post(
            url, json=params, headers=headers, timeout=timeout
        ) as resp:
            resp.raise_for_status()
            # Expect JSON output; change if server returns other format
            return await resp.json()


class ContextStore:
    """
    Stores all tool outputs. Keeps per-tool history and latest value.
    Provides a compact 'debug' view suitable to send to LLM.
    """

    def __init__(self):
        # history: tool_name -> list[ToolCallRecord]
        self.history: Dict[str, List[ToolCallRecord]] = {}
        # latest: tool_name -> ToolCallRecord (same object as history[-1])
        self.latest: Dict[str, ToolCallRecord] = {}

    def add_record(self, record: ToolCallRecord):
        self.history.setdefault(record.tool, []).append(record)
        self.latest[record.tool] = record

    def get_latest(self, tool_name: str) -> Optional[ToolCallRecord]:
        return self.latest.get(tool_name)

    def as_debug(self, max_items_per_tool: int = 3) -> Dict[str, Any]:
        """
        Return a compact representation of context suitable for sending to LLM.
        Ensures JSON outputs are displayed correctly without being replaced by type names.
        """
        out = {}
        for tool, records in self.history.items():
            recent = []
            for rec in records[-max_items_per_tool:]:
                repr_out = {
                    "call_id": rec.call_id,
                    "ts": rec.ts,
                    "error": rec.error is not None,
                    "output_preview": rec.output,
                }
                # compact representation of outputs
                try:
                    out_sample = rec.output
                    if isinstance(out_sample, str):
                        # Try to parse string as JSON
                        try:
                            parsed_json = json.loads(out_sample)
                            repr_out["output_preview"] = parsed_json
                        except Exception:
                            # Not JSON, keep as string
                            repr_out["output_preview"] = out_sample
                    else:
                        # If output is already JSON-compatible, keep it
                        repr_out["output_preview"] = out_sample
                except Exception:
                    repr_out["output_preview"] = "unserializable"
                recent.append(repr_out)
            out[tool] = recent
        return out


class LLMInterface:
    """
    Iterative LLM interface. Each call returns one JSON object:
      - {"action":"call_tool", "tool":"tool_name", "input": {...}}
      - {"action":"done", "final_response":"..."}
    The client will call the tool exactly with the `input` the LLM returns.
    """

    def __init__(self, model: str = LLM_MODEL, api_key: Optional[str] = LLM_API_KEY):
        self.model = model
        self.api_key = api_key
        if self.api_key:
            self.client = OpenAI(
                api_key=self.api_key, base_url="https://openrouter.ai/api/v1"
            )
        else:
            import logging

            logging.getLogger("dynamic-mcp-client").error(
                "❌ OpenRouter API key not configured properly"
            )
            self.client = None

    async def ask_next_action(
        self,
        user_query: str,
        tools: List[ToolMeta],
        context: ContextStore,
        system_instructions: Optional[str] = None,
    ) -> Dict[str, Any]:
        prompt = self._build_prompt(user_query, tools, context, system_instructions)
        if self.client is None:
            raise RuntimeError(
                "No LLM client available. Provide an SDK or set Anthropic package."
            )
        # call blocking SDK in thread
        user_prompt, sys_inst, tools_descr = prompt
        raw = await asyncio.to_thread(
            self._call_llm_sync, user_prompt, sys_inst, user_query, tools_descr
        )
        # sanitize and parse JSON
        raw = raw.strip()
        if raw.startswith("```"):
            # strip fenced code block
            lines = raw.splitlines()
            if len(lines) >= 2:
                raw = (
                    "\n".join(lines[1:-1])
                    if lines[-1].strip().startswith("```")
                    else "\n".join(lines[1:])
                )
        try:
            parsed = json.loads(raw)
            return parsed
        except Exception:
            # Client-side mitigation for unparsable JSON
            logger.warning("LLM returned non-JSON or unparsable text. Raw:\n%s", raw)

            import time

            error_msg = f"LLM output was unparsable JSON: {raw[:100]}..."

            # Add an error record to context for LLM to see in next iteration
            rec = ToolCallRecord(
                call_id=f"llm_error_{int(time.time())}",
                tool="__llm_error__",
                input={},
                output=None,
                error=error_msg,
            )
            context.add_record(rec)

            # Return a non-standard action to allow the loop to continue
            return {"action": "__llm_error__", "details": error_msg}

    def _build_prompt(
        self,
        user_query: str,
        tools: List[ToolMeta],
        context: ContextStore,
        system_instructions: Optional[str],
    ):
        # concise tools and context summaries
        tools_descr = "\n".join(
            [
                f"- {t.name}: {t.description} (schema: {json.dumps(t.input_schema)})"
                for t in tools
            ]
        )
        ctx = json.dumps(context.as_debug(), indent=2)
        sys_inst = (
            system_instructions
            or "You are an AI agent that executes tools via the MCP client to answer user queries and return results in JSON format. "
            "You must choose the next tool to call based on the user's query and current context. "
            "Always return JSON only, never explanations, markdown, or extra text."
        )
        user_prompt = (
            "Important: always call 'nl_to_sql_tool' first if the task requires database queries. "
            "Do NOT write SQL yourself; the tool generates it.\n\n"
            "You are an intelligent assistant that executes tools to satisfy user requests.\n"
            f"User's request:\n{user_query}\n\n"
            "Available tools (name: description - input schema):\n"
            f"{tools_descr}\n\n"
            "Current context (recent tool outputs):\n"
            f"{ctx}\n\n"
            "Rules:\n"
            "1) Decide only the *next* action; do NOT return multi-step plans.\n"
            "2) Return exactly ONE JSON object ONLY.\n"
            "3) JSON format MUST be:\n"
            '   {"action": "call_tool", "tool": "<tool_name>", "input": { ... }}\n'
            '   OR {"action": "done", "final_response": "..."}\n'
            "4) If a tool needs previous outputs, reference them conceptually but provide concrete input values.\n"
            "5) If unsure or lacking inputs, return 'done' with explanatory final_response.\n"
            "6) Never repeat a tool call with the same input unless explicitly required.\n"
            "7) Always validate that JSON is complete, syntactically correct, and executable.\n"
        )
        return user_prompt, sys_inst, tools_descr

    def _call_llm_sync(
        self, user_prompt: str, sys_inst: str, user_query: str, tools_descr: str
    ) -> str:
        """
        Blockingly call the underlying LLM SDK and return text (string).
        Adapt this method to your SDK's call signature.
        """
        # Example for Anthropic (adapt if your SDK differs):
        if self.client is None:
            raise RuntimeError(
                "No LLM client available. OpenRouter client is not initialized."
            )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": f": system_instructions: {sys_inst}\n",
                    },
                    {
                        "role": "user",
                        "content": f"Natural language query: {user_query}\n",
                    },
                    {"role": "user", "content": user_prompt},
                ],
                tools=tools_descr,
                max_tokens=1000,
                temperature=0,
                top_p=1,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.exception("LLM call failed: %s", e)
            return json.dumps(
                {"action": "done", "final_response": f"LLM call failed: {str(e)}"}
            )


import uuid


class DynamicMCPClient:
    def __init__(self, mcp_base: str = MCP_SERVER_BASE):
        self.mcp = MCPHTTPClient(base_url=mcp_base)
        self.context = ContextStore()
        self.llm = LLMInterface()
        self.tools: List[ToolMeta] = []

    async def initialize(self):
        self.tools = await self.mcp.list_tools()
        logger.info("Discovered tools: %s", [t.name for t in self.tools])

    async def _call_and_store(
        self, tool_name: str, params: Dict[str, Any]
    ) -> ToolCallRecord:
        call_id = f"{tool_name}_{int(time.time())}_{str(uuid.uuid4())[:8]}"
        try:
            output = await self.mcp.call_tool(tool_name, params)
            record = ToolCallRecord(
                call_id=call_id, tool=tool_name, input=params, output=output, error=None
            )
            self.context.add_record(record)
            logger.info(
                "Tool %s executed successfully (call_id=%s)", tool_name, call_id
            )
            return record
        except Exception as e:
            err = str(e)
            record = ToolCallRecord(
                call_id=call_id, tool=tool_name, input=params, output=None, error=err
            )
            self.context.add_record(record)
            logger.error("Tool %s failed: %s", tool_name, err)
            return record

    async def handle_query(
        self,
        user_query: str,
        system_instructions: Optional[str] = None,
        iteration_limit: int = ITERATION_LIMIT,
    ):
        """
        Main iterative loop:
          - LLM decides next action given user_query, tools, and context
          - If action == call_tool: call it with EXACT params returned, store output
          - If action == done: return final_response
          - Repeat until done or iteration_limit reached
        """
        # Reset context for a new, independent operation (as requested)
        self.context = ContextStore()

        iteration = 0
        while iteration < iteration_limit:
            iteration += 1
            logger.info("LLM iteration %d for query: %s", iteration, user_query)
            next_action = await self.llm.ask_next_action(
                user_query, self.tools, self.context, system_instructions
            )
            if not isinstance(next_action, dict) or "action" not in next_action:
                # safety fallback
                return {"error": "invalid_llm_response", "raw": next_action}

            action = next_action.get("action")
            if action == "done":
                final_resp = next_action.get("final_response", "Done.")
                logger.info("LLM signaled done: %s", final_resp)
                return {
                    "final_response": final_resp,
                    "context": self.context.as_debug(),
                }
            elif action == "call_tool":
                tool = next_action.get("tool")
                params = next_action.get("input", {})
                if tool is None:
                    # invalid LLM output; store error and let LLM fix next iteration
                    error_msg = (
                        "LLM returned call_tool without specifying 'tool' field."
                    )
                    logger.warning(error_msg)
                    # store an error record in context for visibility to LLM
                    rec = ToolCallRecord(
                        call_id=f"llm_error_{iteration}",
                        tool="__llm_error__",
                        input=params,
                        output=None,
                        error=error_msg,
                    )
                    self.context.add_record(rec)
                    continue

                # Call the tool exactly with params LLM returned (no substitution)
                logger.info("Calling tool '%s' with params: %s", tool, params)
                record = await self._call_and_store(tool, params)

                # continue loop; LLM will be given updated context next iteration
                continue
            else:
                # unknown action: record and abort
                err = f"Unknown action from LLM: {action}"
                logger.error(err)
                return {
                    "error": "unknown_action",
                    "details": err,
                    "context": self.context.as_debug(),
                }

        # iteration_limit reached: ask LLM to produce best-effort final answer
        logger.warning(
            "Iteration limit reached. Asking LLM to summarize the best result."
        )
        # We can ask LLM to produce a final summary with current context by calling ask_next_action with a special instruction
        final = await self.llm.ask_next_action(
            user_query,
            self.tools,
            self.context,
            system_instructions="Iteration limit reached. Produce a final_response summarizing the best you can based on the current context.",
        )
        if isinstance(final, dict) and final.get("action") == "done":
            return {
                "final_response": final.get("final_response"),
                "context": self.context.as_debug(),
            }
        # fallback
        return {"error": "iteration_limit_reached", "context": self.context.as_debug()}


# Request form Frontend
class Query(BaseModel):
    text: str


# Global MCP client
client = None
from contextlib import asynccontextmanager

# Lifespan context to handle startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    global client
    # Initialize MCP client (connect to local server at port 8000)
    client = DynamicMCPClient(mcp_base="http://localhost:8000")
    await client.initialize()
    yield
    # Close client on shutdown
    await client.mcp.close()


app = FastAPI(title="Dynamic MCP Client API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Endpoint to receive query and return result
@app.post("/query")
async def query_agent(query: Query):
    user_input = query.text.strip()
    result = await client.handle_query(user_input)
    # Return result as JSON
    return {"response": result}


# Close client properly on shutdown
@app.on_event("shutdown")
async def shutdown_event():
    await client.mcp.close()


if __name__ == "__main__":
    uvicorn.run("client:app", host="0.0.0.0", port=9000, reload=True)
