class AgentAPIError(Exception):
    """Agent API 请求失败，并记录失败阶段。"""

    def __init__(self, stage: str):
        self.stage = stage

        super().__init__(
            f"Agent API request failed at stage: {stage}"
        )