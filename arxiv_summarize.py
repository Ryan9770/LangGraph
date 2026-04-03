import operator
from typing import TypedDict, Annotated, Sequence
from langchain_community.tools.arxiv.tool import ArxivQueryRun
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

# --- 0. Ollama LLM 로드 ---
# transformers의 복잡한 설정 없이, 이름만 부르면 끝납니다.
print("⏳ Ollama와 연결 중입니다...")
llm = ChatOllama(model="gemma4:e4b", temperature=0)
print("✅ Ollama 연결 완료!\n")

def generate_with_ollama(prompt_text: str) -> str:
    """Ollama 모델에 프롬프트를 전달하고 텍스트 결과를 반환하는 함수"""
    # 텐서 변환, 토큰화, 디코딩 과정이 모두 사라졌습니다!
    response = llm.invoke(prompt_text)
    return response.content.strip()


# --- 1. 상태(State) 정의 ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[dict], operator.add]
    search_query: str  # arXiv에서 검색할 영문 키워드
    paper_data: str    # 검색된 논문 정보 (제목, 저자, 초록 등)

# --- 2. 도구(Tool) 준비: arXiv 논문 검색기 ---
arxiv_tool = ArxivQueryRun(top_k_results=3, doc_content_chars_max=2000) 

# --- 3. 노드(Node) 함수 정의 ---

def reasoning_node(state: AgentState):
    """사용자 질문을 분석하여 arXiv 검색용 '영문 키워드'를 생성하는 노드"""
    user_msg = state["messages"][-1]["content"]
    
    prompt = f"""You are an academic assistant. Extract the core concept from the user's request and translate it into a concise ENGLISH search query for arXiv.
    User Request: "{user_msg}"
    Output ONLY the English search query. Do not add any extra text, quotes, or markdown formatting.
    """
    
    # Ollama 엔진을 사용해 키워드 추출
    response = generate_with_ollama(prompt)
    
    return {"search_query": response}

def search_node(state: AgentState):
    """arXiv에서 실제 논문을 검색하는 노드"""
    query = state["search_query"]
    print(f"\n📚 arXiv 논문 검색 중... 추출된 키워드: [{query}]")
    
    try:
        result = arxiv_tool.run(query)
    except Exception as e:
        result = f"검색 중 오류가 발생했습니다: {e}"
        
    return {"paper_data": result}

def summarize_node(state: AgentState):
    """검색된 논문의 초록을 읽고 한국어로 요약하는 노드"""
    user_msg = state["messages"][-1]["content"]
    papers = state["paper_data"]
    
    if not papers or "No good Arxiv Result" in papers:
        return {"messages": [{"role": "assistant", "content": "관련 논문을 찾지 못했습니다. 검색어를 바꿔서 다시 질문해 주세요."}]}

    prompt = f"""당신은 전문적인 학술 연구원입니다. 아래 검색된 최신 논문 정보들을 바탕으로 사용자의 질문에 답하는 요약 보고서를 한국어로 작성해 주세요.

    [사용자 질문]
    {user_msg}

    [검색된 논문 정보]
    {papers}

    [작성 규칙]
    1. 각 논문별로 '제목', '주요 내용 요약', '연구의 의의'를 명확하게 구분해서 작성하세요.
    2. 전문 용어는 최대한 자연스러운 한국어로 번역하되, 필요한 경우 괄호 안에 영문을 병기하세요.
    3. 글머리 기호를 사용하여 읽기 편하게 작성하세요.
    """
    
    print("\n✍️ Ollama가 논문을 읽고 요약 보고서를 작성 중입니다...\n")
    # Ollama 엔진을 사용해 최종 요약
    final_answer = generate_with_ollama(prompt)
    
    return {"messages": [{"role": "assistant", "content": final_answer}]}

# --- 4. 그래프(흐름) 연결 ---
workflow = StateGraph(AgentState)

workflow.add_node("reason", reasoning_node)
workflow.add_node("search", search_node)
workflow.add_node("summarize", summarize_node)

workflow.set_entry_point("reason")
workflow.add_edge("reason", "search")
workflow.add_edge("search", "summarize")
workflow.add_edge("summarize", END)

app = workflow.compile()

# --- 5. 실행 테스트 ---
if __name__ == "__main__":
    user_input = "최근 거대 언어 모델(LLM)의 환각 현상(Hallucination)을 줄이기 위한 연구들을 찾아줘."
    print(f"👤 사용자 질문: {user_input}")
    
    inputs = {"messages": [{"role": "user", "content": user_input}]}
    
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"✅ 노드 실행 완료: {key}")
            
    print("\n=======================================================")
    print("📝 [논문 요약 리포트]")
    print("=======================================================\n")
    print(value["messages"][-1]["content"])