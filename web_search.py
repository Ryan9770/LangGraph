import operator
from typing import TypedDict, Annotated, Sequence
from langchain_community.tools import DuckDuckGoSearchRun # <- 도구 변경!
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from duckduckgo_search import DDGS # 랭체인 래퍼 대신 원본 라이브러리 사용

# --- 0. Ollama LLM 로드 (Gemma-4-E4B 사용) ---
print("⏳ Ollama(Gemma4)와 연결 중입니다...")
llm = ChatOllama(model="gemma4:e4b", temperature=0)
print("✅ Ollama 연결 완료!\n")

def generate_with_ollama(prompt_text: str) -> str:
    response = llm.invoke(prompt_text)
    return response.content.strip()

# --- 1. 상태(State) 정의 ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[dict], operator.add]
    search_query: str    # 웹 검색용 키워드
    search_result: str   # 검색된 웹페이지 내용들

# --- 2. 도구(Tool) 준비: 일반 웹 검색기 ---
search_tool = DuckDuckGoSearchRun() 

# --- 3. 노드(Node) 함수 정의 ---

def reasoning_node(state: AgentState):
    """사용자 질문을 분석하여 가장 효과적인 '검색 키워드'를 뽑아내는 노드"""
    user_msg = state["messages"][-1]["content"]
    
    # 일반 웹 검색이므로 굳이 영어로 번역할 필요 없이 한국어 키워드도 잘 작동합니다.
    prompt = f"""당신은 정보 검색 전문가입니다. 사용자의 질문에 답하기 위해 인터넷 검색이 필요합니다.
    질문에서 가장 핵심이 되는 검색 키워드 하나만 추출해 주세요.
    [사용자 질문]: "{user_msg}"
    [조건]: 부연 설명이나 따옴표 없이 오직 '검색어'만 출력하세요.
    """
    
    response = generate_with_ollama(prompt)
    return {"search_query": response}

def search_node(state: AgentState):
    """DuckDuckGo를 이용해 실제 인터넷을 검색하는 노드"""
    query = state["search_query"]
    print(f"\n🌐 웹 검색 중... 추출된 키워드: [{query}]")
    
    try:
        # 실제 웹 검색 실행
        result = search_tool.run(query)
    except Exception as e:
        result = f"검색 중 오류가 발생했습니다: {e}"
        
    return {"search_result": result}

def search_video_node(state: AgentState):
    """덕덕고에서 '영상(Video)' 결과만 특정해서 검색하는 노드"""
    query = state["search_query"]
    print(f"\n🎬 덕덕고 영상 검색 중... 키워드: [{query}]")
    
    try:
        # DDGS().videos() 를 사용하면 영상 탭의 결과만 가져옵니다.
        results = DDGS().videos(keywords=query, max_results=3)
        
        # 검색된 결과(리스트 형태)를 보기 좋게 텍스트로 정리
        formatted_results = ""
        for i, video in enumerate(results, 1):
            formatted_results += f"[{i}번 영상]\n"
            formatted_results += f"제목: {video.get('title', '제목 없음')}\n"
            formatted_results += f"설명: {video.get('description', '설명 없음')}\n"
            formatted_results += f"링크: {video.get('content', '링크 없음')}\n"
            formatted_results += f"출처: {video.get('publisher', '출처 미상')}\n\n"
            
        if not formatted_results:
            formatted_results = "검색된 영상이 없습니다."
            
    except Exception as e:
        formatted_results = f"검색 중 오류가 발생했습니다: {e}"
        
    return {"search_result": formatted_results}

def route_search_type(state: AgentState):
    """사용자 질문에 따라 검색 경로를 결정하는 라우터 함수"""
    user_msg = state["messages"][-1]["content"]
    
    prompt = f"""당신은 라우터입니다. 다음 질문이 학술 논문 검색이 필요한지, 일반 인터넷 검색이 필요한지 판단하세요.
    질문: "{user_msg}"
    영상과 관련된 질의가 포함되어있으면 오직 'VIDEO', 일반 검색이면 오직 'WEB' 이라고만 출력하세요."""
    
    decision = generate_with_ollama(prompt)
    
    return decision

def summarize_node(state: AgentState):
    """긁어온 웹 문서들을 읽고 사용자가 원하는 답변을 생성하는 노드"""
    user_msg = state["messages"][-1]["content"]
    web_data = state["search_result"]
    
    if not web_data:
        return {"messages": [{"role": "assistant", "content": "검색 결과가 없습니다."}]}

    prompt = f"""당신은 유능한 정보 분석가입니다. 아래 인터넷 검색 결과들을 바탕으로 사용자의 질문에 정확하고 명확하게 답변해 주세요.

    [사용자 질문]
    {user_msg}

    [인터넷 검색 결과]
    {web_data}

    [작성 규칙]
    1. 검색 결과에 없는 내용을 지어내지 마세요. (환각 방지)
    2. 내용을 논리적으로 정리하고 읽기 쉽게 글머리 기호를 사용하세요.
    3. 친절하고 자연스러운 한국어로 작성하세요.
    """
    
    print("\n✍️ 모델이 웹 검색 결과를 읽고 답변을 정리 중입니다...\n")
    final_answer = generate_with_ollama(prompt)
    
    return {"messages": [{"role": "assistant", "content": final_answer}]}

# --- 4. 그래프(흐름) 연결 ---
workflow = StateGraph(AgentState)

workflow.add_node("reason", reasoning_node)
workflow.add_node("search", search_node)
workflow.add_node("search_video", search_video_node)
workflow.add_node("summarize", summarize_node)

workflow.set_entry_point("reason")

workflow.add_conditional_edges(
    "reason",                  # 출발지: reason 노드가 끝난 직후에
    route_search_type,         # 판단 기준: 우리가 만든 if문 함수를 실행해서
    {
        # 함수의 리턴값에 따라 다음 노드를 연결하는 딕셔너리(Dict)입니다.
        "VIDEO": "search_video",  
        "WEB": "search"       
    }
)

workflow.add_edge("search_video", "summarize")
workflow.add_edge("search", "summarize")
workflow.add_edge("summarize", END)

app = workflow.compile()

# --- 5. 실행 테스트 ---
if __name__ == "__main__":
    # 일반적인 상식, 뉴스, 정보 등 아무거나 물어보세요!
    user_input = "트럼프의 대국민 연설 영상을 찾아줘"
    print(f"👤 사용자 질문: {user_input}")
    
    inputs = {"messages": [{"role": "user", "content": user_input}]}
    
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"✅ 노드 실행 완료: {key}")
            
    print("\n=======================================================")
    print("📝 [AI 검색 답변]")
    print("=======================================================\n")
    print(value["messages"][-1]["content"])