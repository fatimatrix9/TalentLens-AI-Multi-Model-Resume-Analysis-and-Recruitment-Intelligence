import io
import pypdf
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Dict, Any

from fastapi.middleware.cors import CORSMiddleware

from src.models.pipeline_orchestrator import SmartHirePipeline

app = FastAPI(title="SmartHire API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = SmartHirePipeline()

class ScreenRequest(BaseModel):
    job_description: str
    candidates: List[Dict[str, Any]]

@app.post("/api/v1/screen")
def screen_candidates(req: ScreenRequest):
    if len(req.candidates) > 50:
        raise HTTPException(status_code=400, detail="Max 50 candidates allowed per request.")
        
    jd_words = len(req.job_description.split())
    if jd_words < 100:
        raise HTTPException(status_code=400, detail="Minimum JD length is 100 words.")
        
    try:
        result = pipeline.run(req.job_description, req.candidates)
        return result.dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/pipeline/explain")
def pipeline_explain():
    explanation = pipeline.explain_pipeline()
    return explanation

@app.get("/api/v1/models/{model_id}/info")
def model_info(model_id: int):
    if model_id == 1:
        return pipeline.model1.explain()
    elif model_id == 2:
        return pipeline.model2.explain()
    elif model_id == 3:
        return pipeline.model3.explain()
    else:
        raise HTTPException(status_code=404, detail="Model ID must be 1, 2, or 3.")

@app.post("/api/v1/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    try:
        contents = await file.read()
        pdf_reader = pypdf.PdfReader(io.BytesIO(contents))
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return {"text": text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF Parse Error: {str(e)}")
