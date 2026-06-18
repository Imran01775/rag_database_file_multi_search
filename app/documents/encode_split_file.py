from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastapi import File
from pypdf import PdfReader

class FileProcessing:
    async def encode_split_file(file: File(...)):
        if file.filename.endswith(".txt"):
            content = await file.read()
            text = content.decode("utf-8")

        if file.filename.endswith(".pdf"):
            reader = PdfReader(file.file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = splitter.split_text(text)
        return chunks


