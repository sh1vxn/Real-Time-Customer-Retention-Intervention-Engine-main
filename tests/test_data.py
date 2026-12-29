from src.data.make_dataset import generate_customer_profiles


def test_data_shape():
    """Ensure we generate the correct amount of data."""
    df = generate_customer_profiles(n=100)
    assert len(df) == 100
    assert "customer_id" in df.columns


def test_no_nulls():
    """Ensure our simulation doesn't create broken empty rows."""
    df = generate_customer_profiles(n=50)
    assert df.isnull().sum().sum() == 0


def test_dtypes_match_feature_store():
    """Feast entity/feature dtypes: customer_id INT64, usage INT64."""
    df = generate_customer_profiles(n=20)
    assert str(df["customer_id"].dtype) == "int64"
    assert str(df["avg_daily_usage_min"].dtype).startswith("int")
    assert set(df["churn"].unique()) <= {0, 1}


def test_reproducible():
    a = generate_customer_profiles(n=50)
    b = generate_customer_profiles(n=50)
    assert a.drop(columns=["event_timestamp", "created_timestamp"]).equals(
        b.drop(columns=["event_timestamp", "created_timestamp"])
    )
