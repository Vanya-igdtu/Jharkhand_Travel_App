from langchain_core.messages import HumanMessage
from langchain_community.chat_models import ChatOllama
import json

def chat_node(state):
    llm = ChatOllama(model="llama3.2", base_url="http://127.0.0.1:11434")
    prompt = f"""
    Context:
    Preferences: {json.dumps(state['preferences'], indent=2)}
    Itinerary: {state['itinerary']}

    User Question:
    {state['user_question']}

    Respond conversationally with insights or suggestions : keep your response brief
    {{ "chat_response": "Your response here" }}
    """
    try:
        result = llm.invoke([HumanMessage(content=prompt)]).content
        try:
            parsed = json.loads(result.strip())
            response = parsed.get("chat_response", result.strip())
        except json.JSONDecodeError:
            response = result.strip()
        chat_entry = {"question": state['user_question'], "response": response}
        chat_history = state.get('chat_history', []) + [chat_entry]
        return {"chat_response": response, "chat_history": chat_history}
    except Exception as e:
        # Always return a user-visible fallback so the UI never shows a blank
        fallback = (
            "I'm having trouble reaching the AI model right now. "
            "Please ensure Ollama is running (http://127.0.0.1:11434) and the model 'llama3.2' is available."
        )
        chat_entry = {"question": state.get('user_question', ''), "response": fallback}
        chat_history = state.get('chat_history', []) + [chat_entry]
        return {"chat_response": fallback, "warning": str(e), "chat_history": chat_history}