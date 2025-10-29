# __package_name__

이 패키지는 __ModuleName__와의 LangChain 통합을 포함하고 있습니다.

## 설치

```bash
pip install -U __package_name__
```

다음 환경 변수를 설정하여 자격 증명을 구성해야 합니다:

* TODO: fill this out

## Chat Models

`Chat__ModuleName__` 클래스는 __ModuleName__의 채팅 모델을 제공합니다.

```python
from __module_name__ import Chat__ModuleName__

model = Chat__ModuleName__()
model.invoke("Sing a ballad of LangChain.")
```

## Embeddings

`__ModuleName__Embeddings` 클래스는 __ModuleName__의 임베딩을 제공합니다.

```python
from __module_name__ import __ModuleName__Embeddings

embeddings = __ModuleName__Embeddings()
embeddings.embed_query("What is the meaning of life?")
```

## LLMs

`__ModuleName__LLM` 클래스는 __ModuleName__의 LLM을 제공합니다.

```python
from __module_name__ import __ModuleName__LLM

model = __ModuleName__LLM()
model.invoke("The meaning of life is")
```
