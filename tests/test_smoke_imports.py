def test_app_entry_points_import():
    import app.main
    import app.ui.streamlit_app

    assert app.main is not None
    assert app.ui.streamlit_app is not None
