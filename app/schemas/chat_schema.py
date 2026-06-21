from pydantic import BaseModel


class ChatCreate(BaseModel):
    user_id: int
    comment: str
    
class ChatResponse(BaseModel):
    id: int
    user_id: int
    comment: str
    class Config:
        from_attributes = True
        
        
class ChatRequest(BaseModel):
    question:str