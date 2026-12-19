class BaseRateLimiter:
    def bind_cancellation(self, checkpoint):
        self.checkpoint = checkpoint

    def wait(self, rate_limit_params: dict = None):
        pass
