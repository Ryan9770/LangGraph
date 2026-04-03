from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# .env 파일에서 환경 변수 로드
load_dotenv()

# init_chat_model 사용 (권장)
gpt_nano_1 = init_chat_model(
    "openai:gpt-5-nano",
    temperature=0.7,
)

gpt_nano_2 = init_chat_model(
    "openai:gpt-5.4-nano",
    temperature=0.7,
)


# GPT-4.1-mini 사용
response_mini = gpt_nano_1.invoke("LangGraph의 핵심 개념을 설명해주세요.")
print(response_mini)

# GPT-4.1 사용
response_full = gpt_nano_2.invoke("LangGraph의 핵심 개념을 설명해주세요.")
print(response_full)