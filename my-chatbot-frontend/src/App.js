import React, { useState, useRef, useEffect } from 'react';

// --- Configuration for Backend (UPDATED) ---
// Note: Assuming your FastAPI server runs on http://localhost:9000
const BACKEND_BASE_URL = 'http://localhost:9000';
const BACKEND_QUERY_URL = `${BACKEND_BASE_URL}/query`; 

/*
// --- JSON Schema for Structured Output ---
// NOTE: This constant was removed to eliminate the ESLint 'no-unused-vars' warning, 
// as the frontend no longer sends the schema to the custom backend.
// The display logic only relies on checking for the 'results' property.
*/

/**
 * Component to render structured customer data as a table or a paragraph.
 * (This logic remains the same as it handles the display format)
 */
const StructuredDataRenderer = ({ data }) => {
  const results = data.results || [];

  if (results.length === 0) {
    return <p>No customer records matched your query.</p>;
  }

  // Case 1: Single entity -> Paragraph format
  if (results.length === 1) {
    const customer = results[0];
    // Map object entries to bolded key-value pairs
    const details = Object.entries(customer)
      .map(([key, value]) => {
        // Clean up key name for display
        const displayKey = key.split('_').map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(' ');
        return `<strong>${displayKey}:</strong> ${value}`;
      })
      .join('<br/>');

    return (
      <div className="single-entity-view">
        <p dangerouslySetInnerHTML={{ __html: `<strong>${data.reasoning || 'Details retrieved:'}</strong>` }} />
        <div dangerouslySetInnerHTML={{ __html: details }} />
      </div>
    );
  }

  // Case 2: Multiple entities -> Table format
  // Ensure we have results to determine headers
  const headers = Object.keys(results[0]).map(key => key.split('_').map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(' '));
  const originalKeys = Object.keys(results[0]);


  return (
    <div className="table-wrapper">
      <p className="table-reasoning">{data.reasoning || 'Multiple records retrieved:'}</p>
      <table className="data-table-embedded">
        <thead>
          <tr>
            {headers.map((key, index) => <th key={index}>{key}</th>)}
          </tr>
        </thead>
        <tbody>
          {results.map((item, index) => (
            <tr key={item.customer_id || index}>
              {originalKeys.map(key => <td key={key}>{item[key]}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

const App = () => {
  const [messages, setMessages] = useState([
    { role: 'model', text: 'Hello! I am a helpful assistant connected to your custom backend. Ask a general question or try retrieving customer data (e.g., "retrieve the information about customer with the id 5").' }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const chatEndRef = useRef(null);

  // Scrolls to the bottom of the chat window when messages change
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  /**
   * Exponential backoff retry function for API calls.
   */
  const retryFetch = async (fn, retriesLeft = 3, delay = 1000) => {
    try {
      return await fn();
    } catch (error) {
      if (retriesLeft === 0) {
        throw error;
      }
      await new Promise(resolve => setTimeout(resolve, delay));
      return retryFetch(fn, retriesLeft - 1, delay * 2);
    }
  };

  const handleSend = async (e) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;

    const userMessage = input.trim();

    // 1. Add user message to UI
    setMessages(prevMessages => [...prevMessages, { role: 'user', text: userMessage }]);
    setInput('');
    setIsLoading(true);

    // Payload structure matches your FastAPI Query(BaseModel)
    const payload = {
      text: userMessage, 
    };

    const fetcher = async () => {
      // Fetch URL updated to hit your custom backend's /query endpoint
      const response = await fetch(BACKEND_QUERY_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!response.ok) {
        const errorBody = await response.text();
        throw new Error(`Backend API call failed: ${response.status} - ${errorBody}`);
      }
      return response.json();
    };

    try {
      const result = await retryFetch(fetcher);
      let modelResponse = {};
      
      // Your backend returns the agent's output under the 'response' key
      const agentResult = result.response; 
      let responseObj = agentResult;
      
      // 1. Handle potential stringified JSON from backend (unlikely, but safe)
      if (typeof agentResult === 'string') {
        try {
          responseObj = JSON.parse(agentResult);
        } catch (e) {
          // It's a plain string, treat it as the final content
          const plainMessage = { text: agentResult || 'Empty response.', role: 'model' };
          setMessages(prevMessages => [...prevMessages, plainMessage]);
          setIsLoading(false);
          return;
        }
      }

      // 2. Extract key components from the response object
      const finalResponseText = responseObj?.final_response;
      let rawResults = [];

      try {
          // Navigate the deep path to find the list of objects (the true data)
          // response -> context -> query_retrieve_tool -> [0] -> output_preview -> result
          rawResults = responseObj?.context?.query_retrieve_tool?.[0]?.output_preview?.result;
          if (!Array.isArray(rawResults)) {
              rawResults = []; // Ensure it is an array
          }
      } catch (e) {
          // Ignore, rawResults remains empty
      }

      let isStructured = false;
      let finalContent = finalResponseText; // Default to showing the final response text

      // 3. Determine display mode (Table vs. Text)
      if (rawResults.length > 1) {
          // CASE A: MULTIPLE ENTITIES (Table required)
          isStructured = true;
          finalContent = {
              reasoning: finalResponseText, // Use the summary text as the table header/reasoning
              results: rawResults
          };
      } else {
          // CASE B: SINGLE ENTITY, General Query, or Error (Text required)
          isStructured = false;
          finalContent = finalResponseText;
      }


      if (isStructured) {
        // Structured data is passed directly to the StructuredDataRenderer component
        modelResponse = { ...finalContent, role: 'model', isStructured: true };
      } else {
        // Plain text is displayed normally
        modelResponse = { text: finalContent || 'Sorry, I received an empty response from the agent.', role: 'model' };
      }

      // 4. Add model response to UI
      setMessages(prevMessages => [...prevMessages, modelResponse]);

    } catch (error) {
      console.error('Backend Communication Error:', error);
      setMessages(prevMessages => [...prevMessages, { role: 'model', text: `Oops! Could not connect to the backend server at ${BACKEND_QUERY_URL}. Please ensure it is running and accessible.` }]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="chat-app-container">
      <style>{`
        /* Global Reset and Font */
        .chat-app-container {
          font-family: 'Inter', sans-serif;
          display: flex;
          flex-direction: column;
          height: 100vh;
          max-height: 800px;
          max-width: 600px;
          margin: 0 auto;
          border: 1px solid #e0e0e0;
          border-radius: 12px;
          overflow: hidden;
          box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
          background-color: #f9f9f9;
        }

        /* Header */
        .chat-header {
          padding: 1rem;
          background-color: #4a90e2; /* A nice blue */
          color: white;
          font-size: 1.25rem;
          font-weight: 600;
          text-align: center;
        }

        /* Message List */
        .message-list {
          flex-grow: 1;
          padding: 1rem;
          overflow-y: auto;
          display: flex;
          flex-direction: column;
          gap: 1rem;
        }

        /* Message Bubble */
        .message {
          display: flex;
        }

        .message.user {
          justify-content: flex-end;
        }

        .message-bubble {
          max-width: 80%;
          padding: 0.75rem 1rem;
          border-radius: 18px;
          line-height: 1.4;
          word-wrap: break-word;
          box-shadow: 0 1px 1px rgba(0, 0, 0, 0.05);
        }

        .message.user .message-bubble {
          background-color: #4a90e2; /* User bubble color */
          color: white;
          border-bottom-right-radius: 2px;
        }

        .message.model .message-bubble {
          background-color: #ffffff; /* Model bubble color */
          color: #333;
          border: 1px solid #ddd;
          border-bottom-left-radius: 2px;
          /* Ensure structured data renders cleanly */
          padding: 0; 
        }

        .message.model .message-bubble > :not(.table-wrapper):not(.single-entity-view) {
          padding: 0.75rem 1rem; /* Re-apply padding for plain text */
        }
        
        /* Structured Data Styling */
        .table-wrapper {
          padding: 1rem;
          border-radius: 8px;
          overflow-x: auto;
        }
        
        .table-wrapper p.table-reasoning {
            margin-bottom: 0.5rem;
            color: #555;
            font-size: 0.9rem;
        }

        .data-table-embedded {
          width: 100%;
          border-collapse: collapse;
          font-size: 0.8rem;
          margin-top: 0.5rem;
          box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        }

        .data-table-embedded th, .data-table-embedded td {
          border: 1px solid #eee;
          padding: 0.5rem;
          text-align: left;
        }

        .data-table-embedded th {
          background-color: #f0f0f0;
          font-weight: 600;
          color: #333;
        }
        
        .single-entity-view {
          padding: 1rem;
          border-radius: 8px;
          background-color: #f7f9fc;
        }
        
        .single-entity-view strong {
            color: #4a90e2;
        }


        /* Input Form */
        .chat-input-form {
          display: flex;
          padding: 1rem;
          border-top: 1px solid #e0e0e0;
          background-color: white;
        }

        .chat-input {
          flex-grow: 1;
          padding: 0.75rem 1rem;
          border: 1px solid #ccc;
          border-radius: 20px;
          font-size: 1rem;
          outline: none;
          margin-right: 0.5rem;
          transition: border-color 0.2s;
        }

        .chat-input:focus {
          border-color: #4a90e2;
        }

        .send-button {
          padding: 0.75rem 1.5rem;
          background-color: #4a90e2;
          color: white;
          border: none;
          border-radius: 20px;
          cursor: pointer;
          font-weight: 600;
          transition: background-color 0.2s, transform 0.1s;
        }

        .send-button:hover:not(:disabled) {
          background-color: #357ae8;
        }

        .send-button:disabled {
          background-color: #a0c4f7;
          cursor: not-allowed;
        }

        .send-button:active:not(:disabled) {
          transform: scale(0.98);
        }
        
        /* Loading Indicator */
        .loading-indicator {
          display: flex;
          align-items: center;
          padding: 0.75rem 1rem;
          font-size: 0.9rem;
          color: #666;
          justify-content: center;
        }
        
        .dot {
          height: 8px;
          width: 8px;
          background-color: #4a90e2;
          border-radius: 50%;
          margin: 0 4px;
          animation: bounce 1.4s infinite ease-in-out both;
        }

        .dot:nth-child(1) { animation-delay: -0.32s; }
        .dot:nth-child(2) { animation-delay: -0.16s; }

        @keyframes bounce {
          0%, 80%, 100% { transform: scale(0); }
          40% { transform: scale(1.0); }
        }

        /* Responsive adjustments for smaller screens */
        @media (max-width: 650px) {
          .chat-app-container {
            border-radius: 0;
            height: 100vh;
            max-width: 100%;
          }
          .chat-input-form {
            padding: 0.75rem;
          }
          .chat-input {
            padding: 0.6rem 0.8rem;
          }
          .send-button {
            padding: 0.6rem 1rem;
          }
        }
      `}</style>

      <div className="chat-header">
        Backend-Connected Chat
      </div>

      <div className="message-list">
        {messages.map((msg, index) => (
          <div key={index} className={`message ${msg.role}`}>
            <div className="message-bubble">
              {/* Conditional rendering for structured data vs. plain text */}
              {msg.isStructured ? (
                <StructuredDataRenderer data={msg} />
              ) : (
                msg.text
              )}
            </div>
          </div>
        ))}
        {isLoading && (
          <div className="message model">
            <div className="message-bubble">
              <div className="loading-indicator">
                <div className="dot"></div>
                <div className="dot"></div>
                <div className="dot"></div>
              </div>
            </div>
          </div>
        )}
        <div ref={chatEndRef} />
      </div>

      <form className="chat-input-form" onSubmit={handleSend}>
        <input
          type="text"
          className="chat-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Type a message..."
          disabled={isLoading}
        />
        <button
          type="submit"
          className="send-button"
          disabled={!input.trim() || isLoading}
        >
          Send
        </button>
      </form>
    </div>
  );
};

export default App;
