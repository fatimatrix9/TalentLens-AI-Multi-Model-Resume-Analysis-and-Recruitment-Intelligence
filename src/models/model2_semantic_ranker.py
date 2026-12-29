import os
import time
import logging
import hashlib
import numpy as np
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SemanticResult(BaseModel):
    candidate_id: str
    overall_similarity: float
    skills_alignment: float
    responsibility_alignment: float
    weighted_score: float
    passed_filter: bool
    percentile_rank: float
    embedding_dimensions: int = 384

class SemanticRanker:
    def __init__(self):
        """
        Initialize the Semantic Ranker leveraging SentenceTransformers.
        """
        logger.info("Initializing Semantic Ranker model...")
        
        # Load SentenceTransformer model - 22M parameter Deep Learning model
        self.model = SentenceTransformer('all-MiniLM-L6-v2') 
        self.embedding_dimensions = self.model.get_sentence_embedding_dimension()
        self.threshold = float(os.getenv("MODEL2_THRESHOLD", "0.55"))
        
        # Cache text embeddings to avoid re-encoding matching text
        self._cache = {}
        
        logger.info(
            f"model_loaded: all-MiniLM-L6-v2, "
            f"embedding_dimensions: {self.embedding_dimensions}"
        )

    def encode(self, text: str) -> np.ndarray:
        """
        Encode text to embedding vector, normalize it for faster cosine similarity via dot product.
        Uses internal caching based on text hash line inputs.
        """
        if not text or not isinstance(text, str):
            text = ""
            
        text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
        
        if text_hash in self._cache:
            return self._cache[text_hash]
            
        # Encode
        embedding = self.model.encode(text)
        
        # Normalize to unit length
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
            
        self._cache[text_hash] = embedding
        return embedding

    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity as the dot product.
        (Valid because vectors are normalized to unit length).
        """
        # Returns float between -1 and 1 (typically 0-1 for normalized texts in minilm)
        return float(np.dot(emb1, emb2))

    def _extract_section(self, text: str, keywords: List[str]) -> str:
        """
        A minimalist utility to loosely simulate parsing JD standard sections 
        if actual explicit parsed dictionary is not given.
        """
        if not text:
            return ""
            
        lines = text.splitlines()
        extracted = []
        in_section = False
        
        for line in lines:
            line_clean = line.lower().strip()
            # If we hit a section matching one of our keywords 
            if len(line_clean) < 40 and any(kw in line_clean for kw in keywords):
                in_section = True
                extracted.append(line)
                continue
                
            # If we hit another title-like line, stop gathering
            if in_section and len(line_clean) < 40 and line.istitle() and not any(kw in line_clean for kw in keywords):
                in_section = False
                
            if in_section:
                extracted.append(line)
                
        # Fallback entirely to whole text if we got zero or too short of a match
        res_text = "\n".join(extracted).strip()
        if len(res_text) < 20: 
            return text
        return res_text

    def rank(self, jd_text: str, candidates: List[Dict[str, Any]], top_k: Optional[int] = None) -> List[SemanticResult]:
        """
        Given the job description, encode and compare overall text and subsets
        against a list of candidate dictionaries.
        """
        # Encode JD sections separately
        jd_skills_text = self._extract_section(jd_text, ['skills', 'qualifications', 'requirements'])
        jd_resp_text = self._extract_section(jd_text, ['responsibilities', 'duties', 'what you will do', 'experience'])
        
        jd_overall_emb = self.encode(jd_text)
        jd_skills_emb = self.encode(jd_skills_text)
        jd_resp_emb = self.encode(jd_resp_text)
        
        results = []
        weighted_scores = []
        
        for cand in candidates:
            # Safely handle variations in candidate dict keys
            cand_id = str(cand.get('candidate_id', cand.get('id', 'unknown')))
            cand_full = cand.get('resume_text', cand.get('text', ''))
            
            # If explicit sections exist, use them; otherwise run pseudo-extraction
            cand_skills = cand.get('skills', self._extract_section(cand_full, ['skills', 'technical', 'abilities']))
            cand_exp = cand.get('experience', self._extract_section(cand_full, ['experience', 'work history', 'career']))
            
            # Encode Candidate
            cand_overall_emb = self.encode(cand_full)
            cand_skills_emb = self.encode(cand_skills)
            cand_exp_emb = self.encode(cand_exp)
            
            # Compute similarities
            overall_sim = self.compute_similarity(jd_overall_emb, cand_overall_emb)
            skills_sim = self.compute_similarity(jd_skills_emb, cand_skills_emb)
            resp_sim = self.compute_similarity(jd_resp_emb, cand_exp_emb)
            
            # Weighted combination
            weighted_score = (0.5 * overall_sim) + (0.3 * skills_sim) + (0.2 * resp_sim)
            weighted_scores.append(weighted_score)
            
            results.append({
                'candidate_id': cand_id,
                'overall_similarity': float(max(0, min(1, overall_sim))),
                'skills_alignment': float(max(0, min(1, skills_sim))),
                'responsibility_alignment': float(max(0, min(1, resp_sim))),
                'weighted_score': float(max(0, min(1, weighted_score))),
                'passed_filter': bool(weighted_score > self.threshold),
                'embedding_dimensions': self.embedding_dimensions,
                'percentile_rank': 0.0 # Placeholder, updated below
            })

        # Calculate percentiles relative to this batch
        if weighted_scores:
            scores_array = np.array(weighted_scores)
            for i, res in enumerate(results):
                current_score = res['weighted_score']
                # Percentile rank: % of scores lower than this one
                percentile = (np.sum(scores_array < current_score) / len(scores_array)) * 100.0
                res['percentile_rank'] = round(float(percentile), 2)
                
        # Parse cleanly to Pydantic objects & Sort
        semantic_results = [SemanticResult(**r) for r in results]
        semantic_results.sort(key=lambda x: x.weighted_score, reverse=True)
        
        if top_k is not None:
            semantic_results = semantic_results[:top_k]
            
        return semantic_results

    def explain(self) -> Dict[str, Any]:
        """
        Explainability dictionary for Model 2.
        """
        return {
            "model_type": "Sentence Transformers (all-MiniLM-L6-v2)",
            "description": "Semantic similarity using modern contextual embeddings to capture real structural meaning beyond keyword matches.",
            "architecture": "6-layer transformer, 384 dimensions",
            "parameters": "22 million",
            "training_data": "1B+ sentence pairs",
            "strengths": [
                "Understands meaning, not just syntax",
                "Resolves nuanced synonyms (e.g., 'developer' vs 'software engineer')",
                "Scores effectively on dense text without overt overlaps"
            ],
            "limitations": [
                "Inference acts slower than classical rules",
                "Can sometimes overlook absolute necessary hard skills if buried",
                "Averaged sentence embeddings lose sequence ordering detail on long documents"
            ],
            "inference_time": "~50ms per candidate"
        }
