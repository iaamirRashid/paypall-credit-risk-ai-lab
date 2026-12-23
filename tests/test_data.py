import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from credit_risk.data import generate_synthetic_data,validate_data,FEATURES
def test_data_schema():
    df=generate_synthetic_data(500,7)
    assert validate_data(df)
    assert set(FEATURES).issubset(df.columns)
    assert set(df.default_90d.unique()).issubset({0,1})
    assert df.application_id.is_unique
