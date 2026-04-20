# Русскоязычная LLM: pretraining mini-Llama и SFT Qwen

<p align="center">
  <img src="assets/project-banner.svg" alt="Баннер проекта" width="100%">
</p>

<p align="center">
  NLP/LLM-проект: подготовка русскоязычного корпуса, обучение собственного токенизатора, pretraining компактной <code>Llama</code> и post-train <code>SFT</code> модели <code>Qwen</code>.
</p>

## О проекте

В этом проекте реализован полный ноутбук-пайплайн для работы с русскоязычной LLM. Он состоит из двух крупных частей:

- подготовка корпуса художественных текстов, обучение собственного `BPE`-токенизатора и pretraining компактной `Llama` с нуля;
- `SFT` модели `Qwen2.5-0.5B-Instruct` на русскоязычном instruction-датасете `alpaca-cleaned-ru`.

Проект важен не как просто “запуск модели из Hugging Face”, а как полноценный pipeline: от очистки текстового корпуса и токенизации до собственного pretrain и последующего instruction tuning.

## Что сделано

- собран корпус русскоязычных художественных текстов из локальной папки `corpus/`;
- реализована очистка текста, нормализация пунктуации и фильтрация предложений;
- выполнен токен-чанкинг и дедупликация чанков по `sha1`;
- подготовлен `JSONL`-датасет для language modeling;
- обучен собственный `BPE`-токенизатор на `16,000` токенов;
- собран датасет блоков фиксированной длины для pretraining;
- настроен и запущен pretraining компактной `Llama`;
- проведён post-train `SFT` модели `Qwen2.5-0.5B-Instruct` на русском instruction-датасете;
- выполнена качественная проверка генерации до и после `SFT`.

## Pipeline

`corpus -> cleaning -> chunking -> custom tokenizer -> mini-Llama pretrain -> Alpaca RU formatting -> Qwen SFT -> inference`

## Кратко о проекте

| Параметр | Значение |
| --- | --- |
| Тип проекта | Русскоязычный LLM training pipeline |
| Корпус | художественные русскоязычные тексты |
| Количество подготовленных чанков | `16,434` |
| Размер BPE vocabulary | `16,000` |
| block size | `512` |
| train / eval после grouping | `20,788` / `210` |
| Mini-Llama параметры | `158.63M` |
| Qwen для SFT | `Qwen/Qwen2.5-0.5B-Instruct` |
| Датасет для SFT | `d0rj/alpaca-cleaned-ru` |
| Размер train / eval для SFT | `51,222` / `518` |

## Результаты из ноутбука

### Pretraining mini-Llama

По output ноутбука [russian-llm-pretrain-and-sft.ipynb](C:/Users/irakl/Desktop/codes/NLP_PROJECT/russian-llm-pretrain-and-sft.ipynb):

- подготовлено `16,434` уникальных чанка;
- обучен токенизатор с vocab size `16,000`;
- после группировки получено `20,788` train и `210` eval блоков;
- размер модели: `158.630912M` параметров;
- после `500` шагов pretraining:
  - `train_loss = 6.6133`
  - `train_runtime = 800.1s`

Генерация после pretraining уже даёт русскоязычный текст, но он ещё шумный и слабо управляемый.

### SFT Qwen

Для `Qwen2.5-0.5B-Instruct`:

- подготовлен instruction dataset размером `51,760` примеров;
- после фильтрации и split:
  - `51,222` train
  - `518` eval
- после `100` шагов `SFT`:
  - `train_loss = 1.5335`
  - `train_runtime = 235.5s`

### Качественные примеры

По сохранённым ответам в ноутбуке видно:

- базовая модель до `SFT` уже умеет отвечать по-русски, но делает фактические ошибки;
- после `SFT` ответы становятся заметно более структурированными на простых вопросах;
- при этом модель всё ещё неустойчива на более сложных или доменно-специфичных запросах.

Это честно показывает статус проекта: пайплайн уже рабочий, но речь идёт о `research / MVP`-формате, а не о production-ready модели.

## Структура репозитория

```text
.
|-- assets/
|   `-- project-banner.svg
|-- corpus/                         # локальный корпус, не нужен в git
|-- mytok/                          # артефакты токенизатора, не нужны в git
|-- out_llama_ru/                   # чекпойнты pretraining, не нужны в git
|-- russian-llm-pretrain-and-sft.ipynb
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Как запустить

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

После этого открой `russian-llm-pretrain-and-sft.ipynb` и запусти ячейки по порядку.

### Что понадобится локально

- папка `corpus/` с русскоязычными `.txt`-файлами;
- достаточно памяти и GPU для обучения моделей;
- доступ к Hugging Face моделям и датасетам.

## Стек

`Python` `Jupyter` `Transformers` `Datasets` `Tokenizers` `PyTorch` `Llama` `Qwen`

## Что показывает проект

Этот проект демонстрирует навыки:

- подготовки и очистки текстового корпуса для LLM-задачи;
- обучения собственного токенизатора;
- построения language modeling dataset;
- конфигурирования и запуска pretraining компактной decoder-only модели;
- подготовки instruction dataset и проведения supervised fine-tuning;
- анализа генерации до и после дообучения.

## Что можно улучшить дальше

- добавить отдельные автоматические метрики для генерации и instruction following;
- вынести этапы пайплайна из ноутбука в отдельные скрипты;
- сохранить и сравнить несколько checkpoints по качеству генерации;
- добавить inference-скрипт и примеры промптов вне ноутбука;
- провести более длительный `SFT` и сравнить модель до/после на фиксированном наборе русских задач.
