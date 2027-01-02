"""接口由外部组件实现。三个方法都应快速返回，不在对话线程执行网络请求。"""

from __future__ import annotations

from typing import Any, Literal, Protocol, TypedDict


class _VoiceContext(TypedDict, total=False):
    emotion: str


class Request(_VoiceContext):
    request_id: str
    user_id: Any
    text: str


class Reply(TypedDict, total=False):
    request_id: str
    status: Literal["pending", "completed", "failed", "cancelled"]
    text: str
    tone: str
    rate: int
    continue_listening: bool


class LLMBridge(Protocol):
    def submit_text(self, request: Request) -> str:
        """接收完整文本一次，返回原 request_id。"""
        ...

    def poll_reply(self, request_id: str) -> Reply | None:
        """暂无结果时返回 None 或 pending。每份回复必须携带对应的 request_id。"""
        ...

    def cancel_request(self, request_id: str) -> None:
        """取消请求并释放未消费的结果。"""
        ...
