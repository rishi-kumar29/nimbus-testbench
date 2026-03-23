from .core.base_tester import RobustnessTester


class RobustnessTesting:
    def __init__(self, model, X, y, task_type="classification"):
        self.tester = RobustnessTester(model, X, y, task_type=task_type)

    def __getattr__(self, attr):
        return getattr(self.tester, attr)
