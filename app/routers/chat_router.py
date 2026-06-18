from app.services.prompt_service import PromptService
from fastapi import APIRouter, Depends, UploadFile, File
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.chat_schema import ChatResponse, ChatCreate
from app.services.chat_service import ChatService
from app.rag.rag_service import RagService
from app.services.llm_service import LLMService
from app.services.document_search_service import Document_Search_Service

chat_router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@chat_router.post("/", response_model=ChatResponse)
def create_chat(chat: ChatCreate, db: Session = Depends(get_db)):
    return ChatService.create_comment(db, chat)


@chat_router.get("/", response_model=list[ChatResponse])
def get_user_comments(user_id: int, db: Session = Depends(get_db)):
    return ChatService.get_comments(db, user_id)


@chat_router.post("/search", response_model=object)
def get_search_result(question: str, distance_input: float, db: Session = Depends(get_db)):
    context = RagService.retrive_context(db, question, distance_input)
    if context.__len__() == 0:
        return {
            "No useful information available with this sentence."
        }
    generate_prompt = PromptService.generate_prompt(context, question)
    return LLMService.retrive_llm_service_response(generate_prompt)


@chat_router.post("/hybrid_search", response_model=str)
def get_hybrid_search_result(question: str, vector_weight: float = 0.7, keyword_wight: float = 0.3,
                             vector_keyword_threshold: float = 0.5,
                             cross_encoder_limit: int = 5, db: Session = Depends(get_db)
                             ):
    return RagService.retrive_hybrid_search(db, question, vector_weight, keyword_wight,
                                            vector_keyword_threshold,
                                            cross_encoder_limit)


@chat_router.post("/uploaded_file_search_document")
async def upload_file(question: str, file: UploadFile = File(...), vector_weight: float = 0.7,
                      keyword_wight: float = 0.3,
                      vector_keyword_threshold: float = 0.5,
                      cross_encoder_limit: int = 5):
    return await Document_Search_Service.get_document_search_result(file, question, vector_weight, keyword_wight,
                                                                    vector_keyword_threshold, cross_encoder_limit)


@chat_router.post("/uploaded_file_search_document_database")
async def upload_file(question: str, file: UploadFile = File(...), db: Session = Depends(get_db),
                      vector_weight: float = 0.7, keyword_wight: float = 0.3,
                      vector_keyword_threshold: float = 0.5,
                      cross_encoder_limit: int = 5):
    return await Document_Search_Service.get_document_database_search_result(file, question, db, vector_weight,
                                                                             keyword_wight, vector_keyword_threshold,
                                                                             cross_encoder_limit)
