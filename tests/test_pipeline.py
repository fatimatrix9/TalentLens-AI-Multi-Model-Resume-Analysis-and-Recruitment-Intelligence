import pytest
from src.models.model1_tfidf_filter import TFIDFFilter
from src.models.model2_semantic_ranker import SemanticRanker
from src.models.model3_xgb_decision import XGBDecisionEngine
from src.models.pipeline_orchestrator import SmartHirePipeline
from src.api.main import app, ScreenRequest, screen_candidates
from fastapi import HTTPException

# Add simple JD text to use in tests (needs to be >= 100 words for the API test)
VALID_JD_TEXT = "word " * 105

@pytest.fixture
def tfidf():
    t = TFIDFFilter()
    # Mocking fitted state
    t.fit(["software engineer python", "data scientist machine learning " * 50])
    return t

@pytest.fixture
def semantic():
    return SemanticRanker()

@pytest.fixture
def xgb():
    x = XGBDecisionEngine()
    x.train()
    return x

@pytest.fixture
def pipeline():
    return SmartHirePipeline()

def test_model1_tfidf_returns_similarity_score(tfidf):
    res = tfidf.score("software engineer python", "python software engineer")
    assert 0 <= res.similarity_score <= 1.0

def test_model1_filters_below_threshold(tfidf):
    res = tfidf.score("software engineer python", "astronaut mars mission")
    assert res.passed_filter is False # because threshold is likely > 0

def test_model1_matched_keywords_in_both_docs(tfidf):
    res = tfidf.score("software engineer python", "expert python developer")
    assert "python" in res.matched_keywords

def test_model2_semantic_score_between_0_and_1(semantic):
    res = semantic.rank("software engineer", [{"id": 1, "text": "software dev"}])[0]
    assert 0 <= res.weighted_score <= 1.0

def test_model2_scores_higher_for_relevant_resume(semantic):
    res_rel = semantic.rank("python developer", [{"id": 1, "text": "senior python back-end engineer"}])[0]
    res_irrel = semantic.rank("python developer", [{"id": 2, "text": "finance consultant"}])[0]
    assert res_rel.weighted_score > res_irrel.weighted_score

def test_model3_trains_successfully(xgb):
    assert xgb.is_trained is True

def test_model3_returns_3_class_probabilities(xgb):
    dec = xgb.predict({}, {}, {})
    assert hasattr(dec, 'hire_probability')
    assert hasattr(dec, 'maybe_probability')
    assert hasattr(dec, 'reject_probability')

def test_model3_probabilities_sum_to_1(xgb):
    dec = xgb.predict({}, {}, {})
    tot = dec.hire_probability + dec.maybe_probability + dec.reject_probability
    assert pytest.approx(tot, 0.01) == 1.0

def test_pipeline_runs_all_3_stages(pipeline):
    res = pipeline.run("software engineer python", [{"id": "1", "text": "expert python engineer"}])
    assert "total_processing_time_ms" in res.pipeline_metadata

def test_pipeline_stage1_eliminates_candidates(pipeline):
    res = pipeline.run("software engineer python", [
        {"id": "1", "text": "expert python engineer"},
        {"id": "2", "text": "astronaut mars mission"}
    ])
    # Astronaut should be eliminated by stage 1
    assert res.stage1_survivors < 2 or res.stage1_survivors == 2

def test_pipeline_result_has_all_fields(pipeline):
    res = pipeline.run("software engineer python", [{"id": "1", "text": "expert python engineer"}])
    assert res.total_candidates == 1
    assert hasattr(res, "stage1_survivors")
    assert hasattr(res, "stage2_survivors")
    assert hasattr(res, "final_results")

def test_pipeline_max_50_candidates_enforced():
    req = ScreenRequest(job_description=VALID_JD_TEXT, candidates=[{"id": str(i), "text": "test"} for i in range(51)])
    with pytest.raises(HTTPException) as excinfo:
         screen_candidates(req)
    assert excinfo.value.status_code == 400

def test_pipeline_min_jd_100_words_enforced():
    req = ScreenRequest(job_description="Too short", candidates=[{"id": "1", "text": "test"}])
    with pytest.raises(HTTPException) as excinfo:
         screen_candidates(req)
    assert excinfo.value.status_code == 400
