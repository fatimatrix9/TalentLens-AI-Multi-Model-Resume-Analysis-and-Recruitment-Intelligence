import os
import time
import logging
from typing import List, Dict, Any
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TFIDFResult(BaseModel):
    similarity_score: float
    matched_keywords: List[str]
    missing_keywords: List[str]
    keyword_coverage_pct: float
    passed_filter: bool
    processing_time_ms: float

class TFIDFFilter:
    def __init__(self):
        """
        Initialize the TF-IDF vectorizer for classical NLP keyword matching.
        """
        logger.info("Initializing TF-IDF Filter...")
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2), # unigrams and bigrams
            stop_words='english',
            sublinear_tf=True,  # log normalization
            min_df=2            # ignore very rare terms
        )
        # Assuming environment variables are loaded (e.g., via dotenv)
        self.threshold = float(os.getenv("MODEL1_THRESHOLD", "0.25"))
        self.is_fitted = False

    def fit(self, corpus: List[str]) -> None:
        """
        Fit vectorizer on combined JDs + resumes.
        """
        start_time = time.perf_counter()
        self.vectorizer.fit(corpus)
        self.is_fitted = True
        
        vocab_size = len(self.vectorizer.vocabulary_)
        
        logger.info(
            f"Fitted TF-IDF vectorizer in {(time.perf_counter() - start_time) * 1000:.2f}ms. "
            f"vocabulary_size={vocab_size}, n_documents_fitted={len(corpus)}"
        )

    def score(self, jd_text: str, resume_text: str) -> TFIDFResult:
        """
        Score a single resume against a job description.
        Transforms both texts into TF-IDF vectors and calculates cosine similarity.
        Extracts top matching keywords and missing keywords based on TF-IDF weight.
        """
        start_time = time.perf_counter()
        
        if not self.is_fitted:
            logger.warning("Vectorizer not fitted! Fitting on the fly with the provided documents.")
            self.fit([jd_text, resume_text])
            
        # Transform both texts to TF-IDF vectors
        jd_vec = self.vectorizer.transform([jd_text])
        res_vec = self.vectorizer.transform([resume_text])
        
        # Calculate cosine similarity using sklearn
        sim = cosine_similarity(jd_vec, res_vec)[0][0]
        
        # Extract indices of non-zero features
        jd_indices = jd_vec.nonzero()[1]
        res_indices = set(res_vec.nonzero()[1])
        
        # Map feature indices to their TF-IDF scores in the JD
        jd_scores = {idx: jd_vec[0, idx] for idx in jd_indices}
        
        # Identify matching vs missing indices
        matched_indices = [idx for idx in jd_scores if idx in res_indices]
        missing_indices = [idx for idx in jd_scores if idx not in res_indices]
        
        # Sort descending by JD TF-IDF weight
        matched_indices.sort(key=lambda idx: jd_scores[idx], reverse=True)
        missing_indices.sort(key=lambda idx: jd_scores[idx], reverse=True)
        
        # Get feature names mapped by vectorizer
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Top 10 matched and missing terms
        matched_keywords = [feature_names[idx] for idx in matched_indices[:10]]
        missing_keywords = [feature_names[idx] for idx in missing_indices[:10]]
        
        # Calculate coverage percentage
        coverage = len(matched_indices) / len(jd_indices) if len(jd_indices) > 0 else 0.0
        
        processing_time = (time.perf_counter() - start_time) * 1000
        
        return TFIDFResult(
            similarity_score=float(sim),
            matched_keywords=matched_keywords,
            missing_keywords=missing_keywords,
            keyword_coverage_pct=float(coverage * 100),
            passed_filter=bool(sim > self.threshold),
            processing_time_ms=processing_time
        )

    def batch_score(self, jd_text: str, resumes: List[str]) -> List[TFIDFResult]:
        """
        Score a batch of resumes against the JD.
        """
        logger.info(f"Starting batch score for {len(resumes)} resumes...")
        results = []
        passed_count = 0
        
        for resume in resumes:
            result = self.score(jd_text, resume)
            results.append(result)
            if result.passed_filter:
                passed_count += 1
                
        filtered_out = len(resumes) - passed_count
        
        logger.info(
            f"Batch score complete - total_input: {len(resumes)}, "
            f"passed_filter: {passed_count}, filtered_out: {filtered_out}"
        )
        return results

    def explain(self) -> Dict[str, Any]:
        """
        Return the model's metadata and explainability info.
        """
        return {
            "model_type": "TF-IDF + Cosine Similarity",
            "description": "Classical NLP keyword filter using term frequency-inverse document frequency to find exact linguistic overlaps and remove obvious mismatches.",
            "strengths": [
                "Extremely fast computation time",
                "Fully transparent keyword importance",
                "Requires no deep learning hardware or external API calls"
            ],
            "limitations": [
                "Does not understand context or semantics",
                "Struggles with synonyms (e.g., 'JS' vs 'JavaScript')",
                "Penalizes paraphrased but equivalent experience"
            ],
            "use_case": "Fast pre-filtering stage",
            "training_required": False,
            "inference_time": "< 5ms per candidate"
        }
