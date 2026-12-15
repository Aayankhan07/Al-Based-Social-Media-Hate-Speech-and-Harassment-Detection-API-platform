import gc
import weakref

from moderation_api.main import create_app
from moderation_api.settings import Settings


def test_dropped_app_frees_its_engine():
    s = Settings(_env_file=None, env="test", text_detector="stub", review_sample_rate=0.0)
    app = create_app(s)
    ref = weakref.ref(app.state.engine)
    registry = weakref.ref(app.state.metrics_registry)
    del app
    gc.collect()
    assert ref() is None, "engine kept alive after the app was dropped"
    assert registry() is None
