from app.documents.encode_split_file import FileProcessing
from fastapi import File
from app.services.llm_service import LLMService
from app.services.prompt_service import PromptService
from app.rag.rag_service import RagService
from sqlalchemy.orm import Session
from app.rag.hybrid_service.hybrid_search_service import HybridSearchService
from app.rag.hybrid_service.document_search import Document_Search


class Document_Search_Service:
    async def get_document_search_result(file: File(...), question: str, vector_weight: float,
                                         keyword_wight: float,
                                         vector_keyword_threshold_limit: float,
                                         limit: integer):
        searchResult = await Document_Search_Service.common_docuemnt_search_process(file, question, vector_weight,
                                                                                    keyword_wight,
                                                                                    vector_keyword_threshold_limit,
                                                                                    limit)
        propmt_value = PromptService.generate_prompt(searchResult, question)
        return LLMService.retrive_llm_service_response(propmt_value)

    async def get_document_database_search_result(file: File(...), question: str, db: Session, vector_weight: float,
                                                  keyword_wight: float,
                                                  vector_keyword_threshold_limit: float,
                                                  limit: integer):
        searchResult = await Document_Search_Service.common_docuemnt_search_process(file, question, vector_weight,
                                                                                    keyword_wight,
                                                                                    vector_keyword_threshold_limit,
                                                                                    limit)
        response = RagService.retrive_hybrid_search_from_db(db, question, vector_weight, keyword_wight,
                                                            vector_keyword_threshold_limit)
        all_results = (
                searchResult + response
        )

        all_results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        values = HybridSearchService.hybrid_search(all_results, question, 10)
        propmt_value = PromptService.generate_prompt(values, question)
        return LLMService.retrive_llm_service_response(propmt_value)

    async def common_docuemnt_search_process(file: File(...), question: str, vector_weight: float,
                                             keyword_wight: float,
                                             vector_keyword_threshold_limit: float,
                                             limit: integer):
        processedFile = await FileProcessing.encode_split_file(file)
        searchResult = Document_Search.get_search_data(processedFile, question, vector_weight, keyword_wight,
                                                       vector_keyword_threshold_limit, limit)
        searchResult.sort(
            key=lambda x: x["score"],
            reverse=True
        )
        return searchResult
