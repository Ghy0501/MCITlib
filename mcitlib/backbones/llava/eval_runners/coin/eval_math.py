# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
import ast
import hashlib
import os
import argparse
import json
from pathlib import Path
import re
import pickle
import numpy as np
import csv
import pandas as pd
import string
import copy as cp
from collections import defaultdict
import os.path as osp 
import time
from typing import Callable, Iterable

def _safe_parse_list(value, *, strict=False):
    """Parse a serialized Python/JSON list safely without eval()."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(parsed, (list, tuple)):
                return list(parsed)
            if strict:
                raise ValueError(f'Expected list literal, got {type(parsed).__name__}')
            return [parsed]
        if strict:
            raise ValueError(f'Invalid list literal: {value!r}')
        return [value]
    if strict:
        raise ValueError(f'Expected list or string, got {type(value).__name__}')
    return [value]


def _normalize_freeform(value, answer_type=None):
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if answer_type == 'list':
        try:
            parsed = _safe_parse_list(value, strict=True)
            return [str(item).strip() for item in parsed]
        except ValueError:
            return str(value).strip()
    return str(value).strip()


def MathVista_auxeval(model, line):
    prompt = build_mathvista_gpt4_prompt(line)
    # import pdb; pdb.set_trace()
    log = ''
    retry = 5
    prefetched = post_check(line, prefetch=True)
    if prefetched is not False:
        return dict(log='Prefetch succeed', res=prefetched)
    for i in range(retry):
        prediction = line['prediction']
        res = model.generate(prompt, temperature=i * 0.5)

        if FAIL_MSG in res:
            log += f'Try {i}: output is {prediction}, failed to parse.\n'
        else:
            log += 'Succeed'
            return dict(log=log, res=res)
    log += 'All 5 retries failed.\n'
    return dict(log=log, res='')


def post_check(line, prefetch=False):
    res = None
    ans = line['answer']
    response = line['prediction'] if prefetch else line['res']
    if response is None or (isinstance(response, float) and np.isnan(response)):
        return False
    try:
        if line['question_type'] == 'multi_choice':
            ans = line['answer_option']
            choices = list_to_dict(_safe_parse_list(line['choices'], strict=True))
            res = can_infer(response, choices)
            if prefetch:
                return res if res is not False and res is not None else False
        else:
            answer_type = line.get('answer_type') if hasattr(line, 'get') else line['answer_type']
            if answer_type == 'integer':
                res = int(response)
                ans = int(line['answer'])
            elif answer_type == 'float':
                res = float(response)
                ans = float(line['answer'])
            else:
                res = _normalize_freeform(response, answer_type=answer_type)
                ans = _normalize_freeform(ans, answer_type=answer_type)
    except (ValueError, TypeError):
        return False

    if res is not None and res == ans:
        return res if prefetch else True
    return False

import logging
logging.basicConfig(
    format='[%(asctime)s] %(levelname)s - %(filename)s: %(funcName)s - %(lineno)d: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S')

logger_initialized = {}

def get_logger(name, log_file=None, log_level=logging.INFO, file_mode='w'):
    logger = logging.getLogger(name)
    if name in logger_initialized:
        return logger

    for logger_name in logger_initialized:
        if name.startswith(logger_name):
            return logger

    stream_handler = logging.StreamHandler()
    handlers = [stream_handler]

    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = 0
    except ImportError:
        rank = 0

    if rank == 0 and log_file is not None:
        file_handler = logging.FileHandler(log_file, file_mode)
        handlers.append(file_handler)

    formatter = logging.Formatter(
        '[%(asctime)s] %(levelname)s - %(name)s - %(filename)s: %(funcName)s - %(lineno)d: %(message)s')
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.setLevel(log_level)
        logger.addHandler(handler)

    if rank == 0:
        logger.setLevel(log_level)
    else:
        logger.setLevel(logging.ERROR)

    logger_initialized[name] = True
    return logger


def list_to_dict(lst):
    return {chr(65 + i): val for i, val in enumerate(lst)}

def can_infer(answer, choices):
    answer = str(answer)
    copt = can_infer_option(answer, choices)
    return copt if copt else can_infer_text(answer, choices)

def can_infer_option(answer, choices):
    verbose = os.environ.get('VERBOSE', 0)
    # Choices is a dictionary
    if 'Failed to obtain answer via API' in answer:
        return False

    reject_to_answer = [
        "Sorry, I can't help with images of people yet.",
        "I can't process this file.",
        "I'm sorry, but without the image provided",
        'Cannot determine the answer'
    ]
    for err in reject_to_answer:
        if err in answer:
            return 'Z'

    def count_choice(splits, choices, prefix='', suffix=''):
        cnt = 0
        for c in choices:
            if prefix + c + suffix in splits:
                cnt += 1
        return cnt

    answer_mod = cp.copy(answer)
    chars = '.()[],:;!*#{}'
    for c in chars:
        answer_mod = answer_mod.replace(c, ' ')

    splits = [x.strip() for x in answer_mod.split()]
    count = count_choice(splits, choices)

    if count == 1:
        for ch in choices:
            if 'A' in splits and len(splits) > 3 and verbose:
                logger = get_logger('Evaluation')
                logger.info(f'A might be a quantifier in the string: {answer}.')
                return False
            if ch in splits:
                return ch
    elif count == 0 and count_choice(splits, {'Z', ''}) == 1:
        return 'Z'
    return False


def can_infer_text(answer, choices):
    answer = answer.lower()
    assert isinstance(choices, dict)
    for k in choices:
        assert k in string.ascii_uppercase
        choices[k] = str(choices[k]).lower()
    cands = []
    for k in choices:
        if choices[k] in answer:
            cands.append(k)
    if len(cands) == 1:
        return cands[0]
    return False


FAIL_MSG = 'Failed to obtain answer via API.'


def get_gpt4_ICE():
    example_1 = """
Hint: Please answer the question requiring an integer answer and provide the final value,
e.g., 1, 2, 3, at the end.\n
Question: Which number is missing?\n
Model response: The number missing in the sequence is 14.\n
Extracted answer: 14
"""

    example_2 = """
Hint: Please answer the question requiring a floating-point number with one decimal place and provide the final value,
e.g., 1.2, 1.3, 1.4, at the end.\n
Question: What is the fraction of females facing the camera?\n
Model response: The fraction of females facing the camera is 0.6,
which means that six out of ten females in the group are facing the camera.\n
Extracted answer: 0.6
"""

    example_3 = """
Hint: Please answer the question requiring a floating-point number with two decimal places and provide the final value,
e.g., 1.23, 1.34, 1.45, at the end.\n
Question: How much money does Luca need to buy a sour apple candy and a butter-scotch candy? (Unit: $)\n
Model response: Luca needs $1.45 to buy a sour apple candy and a butterscotch candy.\n
Extracted answer: 1.45
"""

    example_4 = """
Hint: Please answer the question requiring a Python list as an answer and provide the final list,
e.g., [1, 2, 3], [1.2, 1.3, 1.4], at the end.\n
Question: Between which two years does the line graph saw its maximum peak?\n
Model response: The line graph saw its maximum peak between 2007 and 2008.\n
Extracted answer: [2007, 2008]
"""

    example_5 = """
Hint: Please answer the question and provide the correct option letter, e.g., A, B, C, D, at the end.\n
Question: What fraction of the shape is blue?\n
Choices: (A) 3/11 (B) 8/11 (C) 6/11 (D) 3/5\n
Model response: The correct answer is (B) 8/11.\n
Extracted answer: B
"""

    return [example_1, example_2, example_3, example_4, example_5]


def build_mathvista_gpt4_prompt(line):
    task_description = """
Please read the following example.
Then extract the answer from the model response and type it at the end of the prompt.\n
"""
    question = line['question']
    prediction = str(line['prediction'])
    prompt = task_description
    examples = get_gpt4_ICE()
    for example in examples:
        prompt += example + '\n'
    prompt += question + '\n'
    prompt += 'Model respone: ' + prediction
    prompt += 'Extracted answer:'
    return prompt

def MathVista_acc(result_file):
    data = load(result_file)
    tot = defaultdict(lambda: 0)
    fetch = defaultdict(lambda: 0)
    hit = defaultdict(lambda: 0)
    lt = len(data)
    skill_list = []
    for i in range(lt):
        item = data.iloc[i]
        cate = item['task']
        tot['Overall'] += 1
        skills = _safe_parse_list(item['skills'], strict=False)
        for skill in skills:
            if skill not in skill_list:
                skill_list.append(skill)
            tot[skill] += 1
        tot[cate] += 1
        if item['log'] == 'Prefetch succeed':
            fetch['Overall'] += 1
            fetch[cate] += 1
            for skill in skills:
                fetch[skill] += 1
        if post_check(item, prefetch=False):
            hit['Overall'] += 1
            hit[cate] += 1
            for skill in skills:
                hit[skill] += 1

    res = defaultdict(list)
    for k in tot.keys():
        res['Task&Skill'].append(k)
        res['tot'].append(tot[k])
        res['prefetch'].append(fetch[k])
        res['hit'].append(hit[k])
        res['prefetch_rate'].append(fetch[k] / tot[k] * 100)
        res['acc'].append(hit[k] / tot[k] * 100)
    res = pd.DataFrame(res)
    return res

def download_file(url, filename=None):
    import urllib.request
    from tqdm import tqdm

    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)

    if filename is None:
        filename = url.split('/')[-1]

    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
            urllib.request.urlretrieve(url, filename=filename, reporthook=t.update_to)
    except Exception as e:
        import logging
        logging.warning(f'{type(e)}: {e}')
        # Handle Failed Downloads from huggingface.co
        if 'huggingface.co' in url:
            url_new = url.replace('huggingface.co', 'hf-mirror.com')
            try:
                download_file(url_new, filename)
                return filename
            except Exception as e:
                logging.warning(f'{type(e)}: {e}')
                raise Exception(f'Failed to download {url}')
        else:
            raise Exception(f'Failed to download {url}')

    return filename

def load_env():
    import logging
    logging.basicConfig(
        format='[%(asctime)s] %(levelname)s - %(filename)s: %(funcName)s - %(lineno)d: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S')

    # try:
    #     import vlmeval
    # except ImportError:
    #     logging.error('VLMEval is not installed. Failed to import environment variables from .env file. ')
    #     return
    # pth = osp.realpath(vlmeval.__path__[0])
    pth = ('./.env')
    pth = osp.realpath(pth)
    if not osp.exists(pth):
        logging.error(f'Did not detect the .env file at {pth}, failed to load. ')
        return

    from dotenv import dotenv_values
    values = dotenv_values(pth)
    for k, v in values.items():
        if v is not None and len(v):
            os.environ[k] = v
    logging.info(f'API Keys successfully loaded from {pth}')

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--result-file', type=str, default='results/llava_v1.5_7b_MathVista_MINI-new.xlsx')
    parser.add_argument('--predictions-file', type=str, default=None)
    parser.add_argument('--question-file', type=str, default=None)
    parser.add_argument('--template-xlsx', type=str, default='llava_v1.5_7b_MathVista_MINI.xlsx')
    # parser.add_argument('--output-dir', type=str, default='./LLaVA/results/CoIN_slim_new_0.8/OCRVQA/Finetune')
    return parser.parse_args()

def build_judge(**kwargs):
    from ._judge_config import MATH_JUDGE_MODEL_MAP
    from .api import OpenAIWrapper
    model = kwargs.pop('model', None)
    kwargs.pop('nproc', None)
    load_env()
    LOCAL_LLM = (os.environ.get('LOCAL_LLM') or '').strip()
    if not LOCAL_LLM:
        model_version = MATH_JUDGE_MODEL_MAP[model]
    else:
        model_version = LOCAL_LLM
        
    model = OpenAIWrapper(model_version, **kwargs)
    return model


def track_progress_rich(
        func: Callable,
        tasks: Iterable = tuple(),
        nproc: int = 1,
        save=None,
        keys=None,
        **kwargs) -> list:

    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm
    if save is not None:
        assert osp.exists(osp.dirname(save)) or osp.dirname(save) == ''
        if not osp.exists(save):
            dump({}, save)
    if keys is not None:
        assert len(keys) == len(tasks)
    if not callable(func):
        raise TypeError('func must be a callable object')
    if not isinstance(tasks, Iterable):
        raise TypeError(
            f'tasks must be an iterable object, but got {type(tasks)}')
    assert nproc > 0, 'nproc must be a positive number'
    res = load(save) if save is not None else {}
    results = [None for _ in range(len(tasks))]

    with ThreadPoolExecutor(max_workers=nproc) as executor:
        futures = []

        for inputs in tasks:
            if not isinstance(inputs, (tuple, list, dict)):
                inputs = (inputs, )
            if isinstance(inputs, dict):
                future = executor.submit(func, **inputs)
            else:
                future = executor.submit(func, *inputs)
            futures.append(future)

        unfinished = set(range(len(tasks)))
        pbar = tqdm(total=len(unfinished))
        try:
            while len(unfinished):
                new_finished = set()
                first_error = None
                for idx in list(unfinished):
                    if futures[idx].done():
                        exc = futures[idx].exception()
                        if exc is not None:
                            if first_error is None:
                                first_error = exc
                            continue
                        results[idx] = futures[idx].result()
                        new_finished.add(idx)
                        if keys is not None:
                            res[keys[idx]] = results[idx]
                if len(new_finished):
                    if save is not None:
                        dump(res, save)
                    pbar.update(len(new_finished))
                    for k in new_finished:
                        unfinished.remove(k)
                if first_error is not None:
                    raise first_error
                time.sleep(0.1)
        finally:
            pbar.close()

    if save is not None:
        dump(res, save)
    return results

MATHVISTA_SCORER_VERSION = 'mathvista_v2'


def _parse_mathvista_row_index(question_id) -> int:
    raw = str(question_id).strip()
    if not raw:
        raise ValueError('Empty MathVista question_id')
    stripped = raw.removeprefix('testmini_')
    try:
        return int(stripped)
    except ValueError as err:
        raise ValueError(f'Invalid MathVista question_id: {question_id!r}') from err


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.partial.{os.getpid()}')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def assemble_mathvista_dataframe(template_df, rows, *, expected_question_ids=None):
    """Fill a clean copy of the MathVista template with zero stale template predictions."""
    excel = template_df.copy(deep=True)
    excel['prediction'] = pd.NA

    seen_qids: set[str] = set()
    filled_rows: dict[int, str] = {}
    ordered_row_indices: list[int] = []
    for row in rows:
        if not isinstance(row, dict) or 'question_id' not in row or 'text' not in row:
            raise ValueError(f'Invalid MathVista prediction record: {row!r}')
        qid = str(row['question_id'])
        if qid in seen_qids:
            raise ValueError(f'Duplicate MathVista question_id: {qid}')
        seen_qids.add(qid)
        row_idx = _parse_mathvista_row_index(qid)
        if row_idx not in excel.index:
            raise KeyError(f'MathVista question_id {qid!r} maps to row {row_idx}, outside template index')
        if row_idx in filled_rows:
            raise ValueError(
                f'Multiple MathVista question_ids ({filled_rows[row_idx]!r}, {qid!r}) map to template row {row_idx}'
            )
        filled_rows[row_idx] = qid
        ordered_row_indices.append(row_idx)
        excel.at[row_idx, 'prediction'] = row['text']

    if expected_question_ids is not None:
        expected_list = [str(qid) for qid in expected_question_ids]
        if not expected_list:
            raise ValueError('Expected MathVista question_id list is empty')
        expected_set = set(expected_list)
        if len(expected_set) != len(expected_list):
            raise ValueError('Expected MathVista question_id list contains duplicates')
        missing = sorted(expected_set - seen_qids)
        extra = sorted(seen_qids - expected_set)
        if missing or extra:
            raise ValueError(
                f'MathVista prediction question_id mismatch: missing={len(missing)} '
                f'(e.g. {missing[:3]}), unexpected={len(extra)} (e.g. {extra[:3]})'
            )
        expected_indices = [_parse_mathvista_row_index(qid) for qid in expected_list]
        if len(set(expected_indices)) != len(expected_indices):
            raise ValueError('Expected MathVista question_ids map to duplicate template rows')
        return excel.loc[expected_indices].reset_index(drop=True)

    if len(filled_rows) != len(excel):
        missing_count = len(excel) - len(filled_rows)
        raise ValueError(
            f'Incomplete MathVista predictions: filled {len(filled_rows)} of {len(excel)} template rows '
            f'({missing_count} missing); refusing to score with stale template predictions'
        )
    return excel


def _load_expected_question_ids(question_file) -> list[str] | None:
    if question_file is None:
        return None
    qpath = Path(question_file)
    questions = json.loads(qpath.read_text(encoding='utf-8'))
    if not isinstance(questions, list):
        raise ValueError(f'Expected JSON list in question file: {qpath}')
    return [str(item['question_id']) for item in questions]


def _read_jsonl_rows(path: Path) -> list[dict]:
    rows = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def rebuild_mathvista_excel_from_jsonl(
    eval_file,
    predictions_file,
    template_xlsx='llava_v1.5_7b_MathVista_MINI.xlsx',
    *,
    question_file=None,
    expected_question_ids=None,
):
    """Assemble an explicit merged JSONL prediction file cleanly into result.xlsx."""
    pred_path = Path(predictions_file)
    if not pred_path.is_file():
        raise FileNotFoundError(f'MathVista predictions JSONL not found: {pred_path}')
    template_path = Path(template_xlsx)
    if not template_path.is_file():
        raise FileNotFoundError(f'MathVista template workbook not found: {template_path}')
    if expected_question_ids is None and question_file is not None:
        expected_question_ids = _load_expected_question_ids(question_file)
    template_df = pd.read_excel(template_path)
    rows = _read_jsonl_rows(pred_path)
    excel = assemble_mathvista_dataframe(template_df, rows, expected_question_ids=expected_question_ids)
    target = Path(eval_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_name(f'.{target.stem}.partial.{os.getpid()}{target.suffix}')
    excel.to_excel(tmp_out, index=False)
    os.replace(tmp_out, target)
    return True


def rebuild_mathvista_excel_from_chunks(
    eval_file,
    chunk_files,
    template_xlsx='llava_v1.5_7b_MathVista_MINI.xlsx',
    *,
    question_file=None,
    expected_question_ids=None,
):
    """Assemble an explicit list of chunk JSONL files into result.xlsx without directory guessing."""
    paths = [Path(item) for item in chunk_files]
    if not paths:
        raise ValueError('chunk_files must be a non-empty explicit list of chunk JSONL paths')
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing MathVista chunk files: {", ".join(missing)}')
    template_path = Path(template_xlsx)
    if not template_path.is_file():
        raise FileNotFoundError(f'MathVista template workbook not found: {template_path}')
    if expected_question_ids is None and question_file is not None:
        expected_question_ids = _load_expected_question_ids(question_file)
    rows = []
    for path in paths:
        rows.extend(_read_jsonl_rows(path))
    template_df = pd.read_excel(template_path)
    excel = assemble_mathvista_dataframe(template_df, rows, expected_question_ids=expected_question_ids)
    target = Path(eval_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_name(f'.{target.stem}.partial.{os.getpid()}{target.suffix}')
    excel.to_excel(tmp_out, index=False)
    os.replace(tmp_out, target)
    return True


def _cell_for_hash(value) -> str:
    if value is None:
        return '<NULL>'
    if isinstance(value, float) and np.isnan(value):
        return '<NULL>'
    return str(value)


def _eval_input_fingerprint(data, judge_model, *, endpoint=''):
    hasher = hashlib.sha256()
    hasher.update(f'{MATHVISTA_SCORER_VERSION}\0{judge_model}\0{endpoint}\0'.encode('utf-8'))
    fields = ('index', 'prediction', 'answer', 'question', 'choices', 'answer_type', 'question_type', 'task', 'skills')
    present = [col for col in fields if col in data.columns]
    hasher.update((','.join(present) + '\n').encode('utf-8'))
    for idx in range(len(data)):
        row = data.iloc[idx]
        values = [_cell_for_hash(row[col]) for col in present]
        hasher.update((json.dumps(values, ensure_ascii=False) + '\n').encode('utf-8'))
    return hasher.hexdigest()


def evaluate(
    eval_file,
    *,
    predictions_file=None,
    question_file=None,
    template_xlsx='llava_v1.5_7b_MathVista_MINI.xlsx',
    **judge_kwargs,
):
        if predictions_file is not None:
            rebuild_mathvista_excel_from_jsonl(
                eval_file,
                predictions_file,
                template_xlsx=template_xlsx,
                question_file=question_file,
            )
        from ._judge_config import resolve_math_judge_config

        load_env()
        model_name = judge_kwargs['model']
        judge_cfg = resolve_math_judge_config(model=model_name, api_base=judge_kwargs.get('api_base'))
        effective_model = judge_cfg['effective_model']
        sanitized_endpoint = judge_cfg['sanitized_api_base']

        suffix = eval_file.split('.')[-1]
        storage = eval_file.replace(f'.{suffix}', f'_{model_name}.xlsx')
        tmp_file = eval_file.replace(f'.{suffix}', f'_{model_name}.pkl')
        meta_file = eval_file.replace(f'.{suffix}', f'_{model_name}.meta.json')
        nproc = judge_kwargs.pop('nproc', 50)
        # nproc = 1

        data = load(eval_file)
        if 'prediction' not in data.columns:
            raise ValueError(f'MathVista workbook missing prediction column: {eval_file}')
        fingerprint = _eval_input_fingerprint(data, effective_model, endpoint=sanitized_endpoint)
        meta_payload = {
            'scorer_version': MATHVISTA_SCORER_VERSION,
            'fingerprint': fingerprint,
            'judge_model': model_name,
            'effective_model': effective_model,
            'endpoint': sanitized_endpoint,
            'samples': len(data),
        }
        cache_valid = False
        if osp.exists(meta_file):
            try:
                saved = json.loads(Path(meta_file).read_text(encoding='utf-8'))
                cache_valid = saved.get('fingerprint') == fingerprint
            except (OSError, ValueError):
                cache_valid = False
        if not cache_valid:
            for stale in (storage, tmp_file):
                if osp.exists(stale):
                    os.remove(stale)
            _atomic_write_json(Path(meta_file), meta_payload)

        if not osp.exists(storage):
            model = build_judge(max_tokens=128, **judge_kwargs)
            # assert model.working(), ('MathVista evaluation requires a working OPENAI API\n' + DEBUG_MESSAGE)
            lt = len(data)
            lines = [data.iloc[i] for i in range(lt)]
            tups = [(model, line) for line in lines]
            indices = [line['index'] for line in lines]

            ans = {}
            if osp.exists(tmp_file):
                ans = load(tmp_file)
            tups = [x for x, i in zip(tups, indices) if i not in ans]
            indices = [i for i in indices if i not in ans]

            if len(indices):
                new_results = track_progress_rich(
                    MathVista_auxeval,
                    tups,
                    nproc=nproc,
                    chunksize=nproc,
                    keys=indices,
                    save=tmp_file,
                )
                ans = load(tmp_file)
                for k, v in zip(indices, new_results):
                    assert k in ans
                    assert ans[k]['log'] == v['log'] and ans[k]['res'] == v['res']

            data['res'] = [ans[idx]['res'] for idx in data['index']]
            data['log'] = [ans[idx]['log'] for idx in data['index']]
            dump(data, storage)
            _atomic_write_json(Path(meta_file), meta_payload)

        score = MathVista_acc(storage)
        score_pth = storage.replace('.xlsx', '_score.csv')
        dump(score, score_pth)
        return score

def LMUDataRoot():
    if 'LMUData' in os.environ and osp.exists(os.environ['LMUData']):
        return os.environ['LMUData']
    home = osp.expanduser('~')
    root = osp.join(home, 'LMUData')
    os.makedirs(root, exist_ok=True)
    return root

def load(f, fmt=None):
    def load_pkl(pth):
        return pickle.load(open(pth, 'rb'))

    def load_json(pth):
        return json.load(open(pth, 'r', encoding='utf-8'))

    def load_jsonl(f):
        lines = open(f, encoding='utf-8').readlines()
        lines = [x.strip() for x in lines]
        if lines[-1] == '':
            lines = lines[:-1]
        data = [json.loads(x) for x in lines]
        return data

    def load_xlsx(f):
        return pd.read_excel(f)

    def load_csv(f):
        return pd.read_csv(f)

    def load_tsv(f):
        return pd.read_csv(f, sep='\t')

    import validators
    if validators.url(f):
        tgt = osp.join(LMUDataRoot(), 'files', osp.basename(f))
        if not osp.exists(tgt):
            download_file(f, tgt)
        f = tgt

    handlers = dict(pkl=load_pkl, json=load_json, jsonl=load_jsonl, xlsx=load_xlsx, csv=load_csv, tsv=load_tsv)
    if fmt is not None:
        return handlers[fmt](f)

    suffix = f.split('.')[-1]
    return handlers[suffix](f)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.complex_, np.complex64, np.complex128)):
            return {'real': obj.real, 'imag': obj.imag}
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        elif isinstance(obj, (np.void)):
            return None
        return json.JSONEncoder.default(self, obj)
# LOAD & DUMP
def dump(data, f, **kwargs):
    def dump_pkl(data, pth, **kwargs):
        pickle.dump(data, open(pth, 'wb'))

    def dump_json(data, pth, **kwargs):
        json.dump(data, open(pth, 'w'), indent=4, ensure_ascii=False, cls=NumpyEncoder)

    def dump_jsonl(data, f, **kwargs):
        lines = [json.dumps(x, ensure_ascii=False, cls=NumpyEncoder) for x in data]
        with open(f, 'w', encoding='utf8') as fout:
            fout.write('\n'.join(lines))

    def dump_xlsx(data, f, **kwargs):
        data.to_excel(f, index=False, engine='xlsxwriter')

    def dump_csv(data, f, quoting=csv.QUOTE_ALL):
        data.to_csv(f, index=False, encoding='utf-8', quoting=quoting)

    def dump_tsv(data, f, quoting=csv.QUOTE_ALL):
        data.to_csv(f, sep='\t', index=False, encoding='utf-8', quoting=quoting)

    handlers = dict(pkl=dump_pkl, json=dump_json, jsonl=dump_jsonl, xlsx=dump_xlsx, csv=dump_csv, tsv=dump_tsv)
    suffix = f.split('.')[-1]
    return handlers[suffix](data, f, **kwargs)


if __name__ == "__main__":
    args = get_args()

    if args.result_file is not None:
        kwargs={'verbose': True, 'retry': 3, 'model': 'gpt-4o-mini'}
        evaluate(
            args.result_file,
            predictions_file=args.predictions_file,
            question_file=args.question_file,
            template_xlsx=args.template_xlsx,
            **kwargs,
        )
