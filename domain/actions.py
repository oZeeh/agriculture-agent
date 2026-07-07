from enum import StrEnum

class AgentAction(StrEnum):
    WATER = "water"
    APPLY_PESTICIDE = "apply_pesticide"
    IGNORE = "ignore"
    NO_RESOURCE = "no_resource"
    STOP = "stop"
