"""__ModuleName__ 채팅 모델."""

from typing import Any, Dict, Iterator, List

from langchain_core.callbacks import (
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field


class Chat__ModuleName__(BaseChatModel):
    # TODO: Replace all TODOs in docstring. See example docstring:
    # https://github.com/langchain-ai/langchain/blob/7ff05357bac6eaedf5058a2af88f23a1817d40fe/libs/partners/openai/langchain_openai/chat_models/base.py#L1120
    """__ModuleName__ 채팅 모델 통합.

    기본 구현은 입력의 첫 `parrot_buffer_length` 문자를 반환합니다.

    # TODO: Replace with relevant packages, env vars.
    설정:
        `__package_name__`을 설치하고 환경 변수
        `__MODULE_NAME___API_KEY`를 설정하세요.

        ```bash
        pip install -U __package_name__
        export __MODULE_NAME___API_KEY="your-api-key"
        ```

    # TODO: Populate with relevant params.
    주요 초기화 인자 — 완성 매개변수:
        model:
            사용할 __ModuleName__ 모델 이름.
        temperature:
            샘플링 온도.
        max_tokens:
            생성할 최대 토큰 수.

    # TODO: Populate with relevant params.
    주요 초기화 인자 — 클라이언트 매개변수:
        timeout:
            요청 타임아웃.
        max_retries:
            최대 재시도 횟수.
        api_key:
            __ModuleName__ API 키. 전달되지 않으면 환경 변수
            __MODULE_NAME___API_KEY에서 읽습니다.

    지원되는 초기화 인자의 전체 목록과 설명은 params 섹션을 참조하세요.

    # TODO: Replace with relevant init params.
    인스턴스화:
        ```python
        from __module_name__ import Chat__ModuleName__

        model = Chat__ModuleName__(
            model="...",
            temperature=0,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            # api_key="...",
            # other params...
        )
        ```

    호출:
        ```python
        messages = [
            ("system", "You are a helpful translator. Translate the user sentence to French."),
            ("human", "I love programming."),
        ]
        model.invoke(messages)
        ```

        ```python
        # TODO: Example output.
        ```

    # TODO: Delete if token-level streaming isn't supported.
    스트리밍:
        ```python
        for chunk in model.stream(messages):
            print(chunk.text, end="")
        ```

        ```python
        # TODO: Example output.
        ```

        ```python
        stream = model.stream(messages)
        full = next(stream)
        for chunk in stream:
            full += chunk
        full
        ```

        ```python
        # TODO: Example output.
        ```

    # TODO: Delete if native async isn't supported.
    비동기:
        ```python
        await model.ainvoke(messages)

        # stream:
        # async for chunk in (await model.astream(messages))

        # batch:
        # await model.abatch([messages])
        ```

        ```python
        # TODO: Example output.
        ```
    # TODO: Delete if .bind_tools() isn't supported.
    도구 호출:
        ```python
        from pydantic import BaseModel, Field

        class GetWeather(BaseModel):
            '''Get the current weather in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")

        class GetPopulation(BaseModel):
            '''Get the current population in a given location'''

            location: str = Field(..., description="The city and state, e.g. San Francisco, CA")

        model_with_tools = model.bind_tools([GetWeather, GetPopulation])
        ai_msg = model_with_tools.invoke("Which city is hotter today and which is bigger: LA or NY?")
        ai_msg.tool_calls
        ```

        ```python
        # TODO: Example output.
        ```

        자세한 내용은 `Chat__ModuleName__.bind_tools()` 메서드를 참조하세요.

    # TODO: Delete if .with_structured_output() isn't supported.
    구조화된 출력:
        ```python
        from typing import Optional

        from pydantic import BaseModel, Field

        class Joke(BaseModel):
            '''Joke to tell user.'''

            setup: str = Field(description="The setup of the joke")
            punchline: str = Field(description="The punchline to the joke")
            rating: int | None = Field(description="How funny the joke is, from 1 to 10")

        structured_model = model.with_structured_output(Joke)
        structured_model.invoke("Tell me a joke about cats")
        ```

        ```python
        # TODO: Example output.
        ```

        자세한 내용은 `Chat__ModuleName__.with_structured_output()`을 참조하세요.

    # TODO: Delete if JSON mode response format isn't supported.
    JSON 모드:
        ```python
        # TODO: Replace with appropriate bind arg.
        json_model = model.bind(response_format={"type": "json_object"})
        ai_msg = json_model.invoke("Return a JSON object with key 'random_ints' and a value of 10 random ints in [0-99]")
        ai_msg.content
        ```

        ```python
        # TODO: Example output.
        ```

    # TODO: Delete if image inputs aren't supported.
    이미지 입력:
        ```python
        import base64
        import httpx
        from langchain_core.messages import HumanMessage

        image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
        image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
        # TODO: Replace with appropriate message content format.
        message = HumanMessage(
            content=[
                {"type": "text", "text": "describe the weather in this image"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                },
            ],
        )
        ai_msg = model.invoke([message])
        ai_msg.content
        ```

        ```python
        # TODO: Example output.
        ```

    # TODO: Delete if audio inputs aren't supported.
    오디오 입력:
        ```python
        # TODO: Example input
        ```

        ```python
        # TODO: Example output
        ```

    # TODO: Delete if video inputs aren't supported.
    비디오 입력:
        ```python
        # TODO: Example input
        ```

        ```python
        # TODO: Example output
        ```

    # TODO: Delete if token usage metadata isn't supported.
    토큰 사용량:
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.usage_metadata
        ```

        ```python
        {'input_tokens': 28, 'output_tokens': 5, 'total_tokens': 33}
        ```

    # TODO: Delete if logprobs aren't supported.
    로그 확률:
        ```python
        # TODO: Replace with appropriate bind arg.
        logprobs_model = model.bind(logprobs=True)
        ai_msg = logprobs_model.invoke(messages)
        ai_msg.response_metadata["logprobs"]
        ```

        ```python
        # TODO: Example output.
        ```
    응답 메타데이터
        ```python
        ai_msg = model.invoke(messages)
        ai_msg.response_metadata
        ```

        ```python
        # TODO: Example output.

        ```
    """  # noqa: E501

    model_name: str = Field(alias="model")
    """모델 이름"""
    parrot_buffer_length: int
    """프롬프트의 마지막 메시지에서 반환할 문자 수."""
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: int | None = None
    stop: list[str] | None = None
    max_retries: int = 2

    @property
    def _llm_type(self) -> str:
        """채팅 모델 타입 반환."""
        return "chat-__package_name_short__"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        """식별 매개변수 딕셔너리 반환.

        이 정보는 LLM을 모니터링할 수 있도록 추적 목적으로 사용되는
        LangChain 콜백 시스템에서 사용됩니다.
        """
        return {
            # The model name allows users to specify custom token counting
            # rules in LLM monitoring applications (e.g., in LangSmith users
            # can provide per token pricing for their model and monitor
            # costs for the given LLM.)
            "model_name": self.model_name,
        }

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """채팅 모델 로직을 구현하기 위해 _generate 메서드를 재정의.

        API 호출, 로컬 모델 호출 또는 입력 프롬프트에 대한 응답을 생성하는
        기타 구현일 수 있습니다.

        Args:
            messages: 메시지 목록으로 구성된 프롬프트.
            stop: 모델이 생성을 중지해야 하는 문자열 목록.
                중지 토큰으로 인해 생성이 중지되면 중지 토큰 자체가
                출력의 일부로 포함되어야 합니다. 현재 모든 모델에서
                강제되지는 않지만, 모델의 출력을 하위에서 파싱하고
                생성이 왜 중지되었는지 이해하기 훨씬 쉬워지므로
                따르는 것이 좋은 관행입니다.
            run_manager: LLM용 콜백이 있는 실행 관리자.
        """
        # Replace this with actual logic to generate a response from a list
        # of messages.
        last_message = messages[-1]
        tokens = last_message.content[: self.parrot_buffer_length]
        ct_input_tokens = sum(len(message.content) for message in messages)
        ct_output_tokens = len(tokens)
        message = AIMessage(
            content=tokens,
            additional_kwargs={},  # Used to add additional payload to the message
            response_metadata={  # Use for response metadata
                "time_in_seconds": 3,
                "model_name": self.model_name,
            },
            usage_metadata={
                "input_tokens": ct_input_tokens,
                "output_tokens": ct_output_tokens,
                "total_tokens": ct_input_tokens + ct_output_tokens,
            },
        )
        ##

        generation = ChatGeneration(message=message)
        return ChatResult(generations=[generation])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """모델의 출력을 스트리밍.

        모델이 스트리밍 방식으로 출력을 생성할 수 있는 경우 이 메서드를 구현해야 합니다.
        모델이 스트리밍을 지원하지 않으면 구현하지 마세요. 그 경우 스트리밍 요청은
        _generate 메서드에서 자동으로 처리됩니다.

        Args:
            messages: 메시지 목록으로 구성된 프롬프트.
            stop: 모델이 생성을 중지해야 하는 문자열 목록.
                중지 토큰으로 인해 생성이 중지되면 중지 토큰 자체가
                출력의 일부로 포함되어야 합니다. 현재 모든 모델에서
                강제되지는 않지만, 모델의 출력을 하위에서 파싱하고
                생성이 왜 중지되었는지 이해하기 훨씬 쉬워지므로
                따르는 것이 좋은 관행입니다.
            run_manager: LLM용 콜백이 있는 실행 관리자.
        """
        last_message = messages[-1]
        tokens = str(last_message.content[: self.parrot_buffer_length])
        ct_input_tokens = sum(len(message.content) for message in messages)

        for token in tokens:
            usage_metadata = UsageMetadata(
                {
                    "input_tokens": ct_input_tokens,
                    "output_tokens": 1,
                    "total_tokens": ct_input_tokens + 1,
                }
            )
            ct_input_tokens = 0
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(content=token, usage_metadata=usage_metadata)
            )

            if run_manager:
                # This is optional in newer versions of LangChain
                # The on_llm_new_token will be called automatically
                run_manager.on_llm_new_token(token, chunk=chunk)

            yield chunk

        # Let's add some other information (e.g., response metadata)
        chunk = ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={"time_in_sec": 3, "model_name": self.model_name},
            )
        )
        if run_manager:
            # This is optional in newer versions of LangChain
            # The on_llm_new_token will be called automatically
            run_manager.on_llm_new_token(token, chunk=chunk)
        yield chunk

    # TODO: Implement if Chat__ModuleName__ supports async streaming. Otherwise delete.
    # async def _astream(
    #     self,
    #     messages: List[BaseMessage],
    #     stop: list[str] | None = None,
    #     run_manager: AsyncCallbackManagerForLLMRun | None = None,
    #     **kwargs: Any,
    # ) -> AsyncIterator[ChatGenerationChunk]:

    # TODO: Implement if Chat__ModuleName__ supports async generation. Otherwise delete.
    # async def _agenerate(
    #     self,
    #     messages: List[BaseMessage],
    #     stop: list[str] | None = None,
    #     run_manager: AsyncCallbackManagerForLLMRun | None = None,
    #     **kwargs: Any,
    # ) -> ChatResult:
