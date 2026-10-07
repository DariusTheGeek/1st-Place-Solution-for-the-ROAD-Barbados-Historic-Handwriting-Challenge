"""Step 21: check a finished combination (step 20) and compare it with reference-001.

    python -m ensemble.check --release bundle-001
    python -m ensemble.check --release replay-reference --replay-reference   # byte-for-byte replay test
    ROAD_RUN_DIR=outputs/runs/bundle-001-limit20 python -m ensemble.check --release bundle-001   # spot check

First the outputs must be those of the latest step-20 run on the current reader outputs and configuration
(``ensemble/stamp.json``); outputs whose inputs changed afterwards are refused. Then it reports:

- test rows: exact matches and every changed row against outputs/reference/submission.csv, and whether
  outputs/submission/final_submission.csv is this run's submission;
- held-out rows, when the run combined those of all five folds: pooled similarity, corpus CER/WER and
  per-fold scores against Train.csv, and the difference from reference-001's held-out similarity;
- per-reader agreement with the saved reference predictions.

A bounded (--limit) run is a spot check: every reading and combined answer on the test rows it read is
compared, exactly as written, with the shipped predictions and answer in outputs/reference/.

A complete test run fails if its final deliverable is missing or differs from its submission.
Reference differences are reported unless --strict-reference is set. Missing or stale inputs always fail.
--no-reference validates generated outputs without the shipped reference predictions (outputs/reference/);
it cannot be combined with --strict-reference or --replay-reference. Held-out rows are still scored against
local Train.csv.
With --replay-reference it is a strict test: the
replayed submission, held-out predictions and held-out scores must equal reference-001 exactly.
"""
import argparse
import json
import os
import sys

import yaml

from common import data, paths
from common.io import read_csv, read_json, sha256, write_csv, write_json
from common.metrics import score_ids
from common.progress import StepLog
from ensemble.streams import load_reader
from ensemble.submission import FINAL, validate


def raw_records(path):
    """{ID: text} of a reader CSV, or {ID: n-best list} of a reader JSONL, exactly as written."""
    if path.suffix == '.jsonl':
        return {r['ID']: r['nbest'] for r in map(json.loads, path.read_text(encoding='utf-8').splitlines())}
    return {r['ID']: r['text'] for r in read_csv(path)}


def spot_check(release, cfg, out):
    """A bounded run's readings and answers on the test rows it read, against the shipped ones."""
    readings, identical, differing = 0, 0, []
    for role, spec in cfg['roles'].items():
        suffix = '.jsonl' if 'nbest' in spec else '.csv'
        for f in data.FOLDS:
            run_file = paths.predictions_file(release, role, 'test', f, suffix)
            if not run_file.exists():
                continue
            shipped = raw_records(paths.reference_predictions_file(role, 'test', f, suffix))
            for k, reading in raw_records(run_file).items():
                readings += 1
                if shipped.get(k) == reading:
                    identical += 1
                else:
                    differing.append(f'{role}/f{f}/{k}')
    answers = {}
    smoke = out / 'smoke' / 'NOT_A_SUBMISSION.csv'
    if smoke.exists():
        answers = {r['ID']: r['Target'] for r in read_csv(smoke)}
    shipped_answers = {r['ID']: r['Target'] for r in read_csv(paths.REFERENCE / 'submission.csv')}
    return dict(test_rows=len(answers), readings=readings, identical_readings=identical,
                answers=len(answers), identical_answers=sum(shipped_answers[k] == v for k, v in answers.items()),
                differing_readings=differing)


def reader_agreement(release, cfg):
    """Exact-match rate and similarity of each reader's run texts against its saved reference texts."""
    out = {}
    for role, spec in cfg['roles'].items():
        for part in ('test', 'oof'):
            for f in data.FOLDS:
                suffix = '.jsonl' if 'nbest' in spec else '.csv'
                run_file = paths.predictions_file(release, role, part, f, suffix)
                if not run_file.exists():
                    continue
                side = run_file.with_suffix('.json')
                no_answer = read_json(side).get('no_answer', []) if side.exists() else []
                ref_no_answer = read_json(paths.REFERENCE / 'predictions' / 'no_answer.json').get(f'{part}/{role}/f{f}', [])
                new = load_reader(run_file, 'nbest' in spec, no_answer)
                old = load_reader(paths.reference_predictions_file(role, part, f, suffix), 'nbest' in spec, ref_no_answer)
                if 'nbest' in spec:
                    new = {k: v[0][0] if v else '' for k, v in new.items() if v is not None}
                    old = {k: v[0][0] if v else '' for k, v in old.items() if v is not None}
                ids = [k for k in old if k in new and old[k] is not None and new[k] is not None]
                if not ids:
                    continue
                s = score_ids(ids, old, new)
                out[f'{role}/{part}/f{f}'] = dict(rows=len(ids), exact_rows=s['exact_rows'],
                                                  similarity_to_reference_texts=s['similarity'])
    return out


def verified_stamp(out, release=None):
    """The stamp of the latest step-20 run, after checking that its configuration, inputs and outputs are
    unchanged since that run."""
    path = out / 'ensemble' / 'stamp.json'
    if not path.exists():
        raise SystemExit(f'error: {os.path.relpath(path, paths.ROOT)} is missing; run step 20 first')
    stamp = read_json(path)
    problems = []
    from ensemble.run import code_sha256
    if release is not None and stamp.get('release') != release:
        problems.append('selected release')
    if stamp.get('code_sha256') != code_sha256():
        problems.append('ensemble source/configuration')
    if stamp.get('config_sha256') != sha256(paths.CONFIGS / 'ensemble.yaml'):
        problems.append('configs/ensemble.yaml')
    for name, digest in stamp['inputs'].items():
        f = paths.ROOT / name
        if not f.is_file() or sha256(f) != digest:
            problems.append(name)
    for name, digest in stamp['outputs'].items():
        f = out / name
        if not f.is_file() or sha256(f) != digest:
            problems.append(os.path.relpath(f, paths.ROOT))
    if problems:
        more = f' (+{len(problems) - 5} more)' if len(problems) > 5 else ''
        raise SystemExit(f'error: changed since step 20 combined them: {", ".join(problems[:5])}{more}; '
                         'rerun step 20')
    if not stamp.get('replay_reference'):
        verify_current_readers(out, stamp)
    return stamp


def verify_current_readers(out, stamp):
    """A check-only run must reject readers whose source, release, images or windows are now stale."""
    from common.cli import parts
    from ensemble.run import load_config, manifest_files, run_window_files, verify_sidecar
    release, limit = stamp['release'], stamp.get('limit')
    cfg = load_config()
    files = manifest_files(release, bounded=bool(limit))
    for part in parts(stamp['rows']):
        windows = run_window_files(release, part, bool(limit))
        folds = data.FOLDS if part == 'test' else stamp['folds']
        for role, spec in cfg['roles'].items():
            suffix = '.jsonl' if 'nbest' in spec else '.csv'
            for fold in folds:
                file = out / 'predictions' / role / part / f'f{fold}{suffix}'
                ids = (data.test_ids() if part == 'test' else data.fold_ids(fold))[:limit or None]
                verify_sidecar(file, role, fold, bounded=bool(limit), release=release,
                               release_files=files, window_files=windows, part=part, ids=ids)


def check_without_reference(out, stamp):
    """Validate generated outputs and score held-out rows without the shipped reference predictions."""
    report = dict(reference_comparison=False, passed=True)
    limit = stamp.get('limit')
    expected_parts = ('test', 'oof') if stamp['rows'] == 'all' else (stamp['rows'],)
    for part in expected_parts:
        if part == 'test':
            name = 'smoke/NOT_A_SUBMISSION.csv' if limit else 'submission.csv'
            ids = data.test_ids()[:limit] if limit else data.test_ids()
        else:
            name = ('smoke/oof_ensemble.csv' if limit or stamp['folds'] != list(data.FOLDS)
                    else 'oof_ensemble.csv')
            ids = sorted(k for fold in stamp['folds'] for k in data.fold_ids(fold)[:limit or None])
        if name not in stamp['outputs']:
            raise ValueError(f'missing required output in ensemble stamp: {name}')
        file = out / name
        records = read_csv(file)
        if not records or list(records[0]) != ['ID', 'Target']:
            raise ValueError(f'{name}: header must be ID,Target')
        errors = validate(ids, [(r['ID'], r['Target']) for r in records])
        if errors:
            raise ValueError(f'{name}: ' + '; '.join(errors))
        info = dict(rows=len(records), sha256=sha256(file))
        if part == 'test' and not limit:
            info['final_submission_identical'] = FINAL.is_file() and sha256(FINAL) == info['sha256']
            report['passed'] = report['passed'] and info['final_submission_identical']
        if part == 'oof':
            info['scores'] = score_ids(ids, dict(data.train_rows()), {r['ID']: r['Target'] for r in records})
        report[part] = info
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', required=True)
    p.add_argument('--replay-reference', action='store_true')
    p.add_argument('--strict-reference', action='store_true',
                   help='require a complete test submission identical to the frozen reference')
    p.add_argument('--no-reference', action='store_true',
                   help='check generated outputs without comparing them with the shipped reference predictions')
    args = p.parse_args()
    if args.no_reference and (args.strict_reference or args.replay_reference):
        p.error('--no-reference cannot be combined with reference replay or strict comparison')
    cfg = yaml.safe_load((paths.CONFIGS / 'ensemble.yaml').read_text())
    out = paths.run_dir(args.release)
    with StepLog(args.release, '21_check', packages=('rapidfuzz', 'PyYAML')) as log:
        stamp = verified_stamp(out, args.release)
        if bool(stamp.get('replay_reference')) != args.replay_reference:
            p.error('use --replay-reference exactly when checking a reference replay')
        if args.strict_reference and (stamp.get('limit') or 'submission.csv' not in stamp['outputs']):
            p.error('--strict-reference requires a complete test submission')
        if args.no_reference:
            report = dict(release=args.release, rows=stamp['rows'], limit=stamp.get('limit'),
                          stamp_sha256=sha256(out / 'ensemble' / 'stamp.json'),
                          **check_without_reference(out, stamp))
            write_json(out / 'check.json', report)
            log.output(out / 'check.json', sha256(out / 'check.json'))
            log.metric(passed=report['passed'], reference_comparison=False)
            print('output validation without reference: ' + ('PASS' if report['passed'] else 'FAIL'))
            return 0 if report['passed'] else 1
        if stamp.get('limit'):
            spot = spot_check(args.release, cfg, out)
            report = dict(release=args.release, rows=stamp['rows'], limit=stamp['limit'],
                          stamp_sha256=sha256(out / 'ensemble' / 'stamp.json'), spot_check=spot, passed=True)
            write_json(out / 'check.json', report)
            log.output(out / 'check.json', sha256(out / 'check.json'))
            log.metric(**{k: v for k, v in spot.items() if k != 'differing_readings'})
            if not spot['readings'] and not spot['answers']:
                print('spot check: this run read no test rows; nothing to compare with the shipped predictions',
                      flush=True)
            else:
                print(f"spot check: {spot['identical_readings']} of {spot['readings']} readings and "
                      f"{spot['identical_answers']} of {spot['answers']} answers on the first {spot['test_rows']} "
                      f"test rows are identical to the shipped ones "
                      f"(details: {os.path.relpath(out / 'check.json', paths.ROOT)})", flush=True)
            return 0
        report = dict(release=args.release, rows=stamp['rows'], stamp_sha256=sha256(out / 'ensemble' / 'stamp.json'))
        changed = []
        if 'submission.csv' in stamp['outputs']:
            sub = out / 'submission.csv'
            ref_rows = {r['ID']: r['Target'] for r in read_csv(paths.REFERENCE / 'submission.csv')}
            records = read_csv(sub)
            if not records or list(records[0]) != ['ID', 'Target']:
                raise SystemExit('error: submission header must be ID,Target')
            errors = validate(data.test_ids(), [(r['ID'], r['Target']) for r in records])
            if errors:
                raise SystemExit('error: invalid submission: ' + '; '.join(errors))
            new_rows = {r['ID']: r['Target'] for r in records}
            test_ids = data.test_ids()
            changed = [(k, ref_rows[k], new_rows[k]) for k in test_ids if ref_rows[k] != new_rows[k]]
            report['test'] = dict(submission_sha256=sha256(sub), reference_sha256=sha256(paths.REFERENCE / 'submission.csv'),
                                  rows=len(test_ids), exact_matches=len(test_ids) - len(changed),
                                  changed_rows=len(changed))
            if not args.replay_reference:
                report['test']['final_submission'] = dict(
                    path=os.path.relpath(FINAL, paths.ROOT),
                    identical=FINAL.is_file() and sha256(FINAL) == report['test']['submission_sha256'])
            write_csv(out / 'changed_rows.csv', ('ID', 'reference', 'new'), changed)
        else:
            report['test'] = 'n/r: this run did not combine the test rows'

        held = None
        if 'oof_ensemble.csv' in stamp['outputs']:
            refs = dict(data.train_rows())
            held = {r['ID']: r['Target'] for r in read_csv(out / 'oof_ensemble.csv')}
            ids = sorted(refs)
            pooled = score_ids(ids, refs, held)
            per_fold = {str(f): score_ids([k for k in ids if data.folds()[k] == f], refs, held) for f in data.FOLDS}
            target = cfg['check']['reference_similarity']
            report['heldout'] = dict(pooled=pooled, per_fold=per_fold, reference_similarity=target,
                                     difference=pooled['similarity'] - target)
        else:
            report['heldout'] = 'n/r: this run did not combine the held-out rows of all five folds (--rows all)'

        if args.replay_reference:
            replay = {}
            if isinstance(report['test'], dict):
                replay['submission_bytes_identical'] = report['test']['submission_sha256'] == report['test']['reference_sha256']
            if held is not None:
                ref_scores = read_json(paths.REFERENCE / 'scores.json')['pooled']
                ref_oof = {r['ID']: r['Target'] for r in read_csv(paths.REFERENCE / 'oof_ensemble.csv')}
                replay['heldout_predictions_identical'] = held == ref_oof
                replay['heldout_scores_identical'] = all(report['heldout']['pooled'][k] == ref_scores[k]
                                                         for k in ref_scores)
            if not replay:
                raise SystemExit('error: the replay combined neither the test rows nor all five folds of held-out rows')
            report['replay'] = replay
            report['passed'] = all(replay.values())
        else:
            report['reader_agreement'] = reader_agreement(args.release, cfg)
            report['passed'] = (not isinstance(report['test'], dict)
                                or report['test']['final_submission']['identical'])
            if args.strict_reference:
                report['strict_reference'] = report['test']['submission_sha256'] == report['test']['reference_sha256']
                report['passed'] = report['passed'] and report['strict_reference']
        write_json(out / 'check.json', report)
        log.output(out / 'check.json', sha256(out / 'check.json'))
        log.metric(passed=report['passed'], changed_rows=len(changed))

    test_text = (f"{report['test']['exact_matches']}/{report['test']['rows']} test rows match reference-001"
                 + (f" ({report['test']['changed_rows']} changed: changed_rows.csv)" if changed else '')
                 if isinstance(report['test'], dict) else report['test'])
    held_text = (f"held-out similarity {report['heldout']['pooled']['similarity']:.6f} "
                 f"(reference-001 {report['heldout']['reference_similarity']:.6f}, "
                 f"difference {report['heldout']['difference']:+.6f})" if isinstance(report['heldout'], dict)
                 else report['heldout'])
    print(f'check: {test_text}; {held_text}')
    if 'replay' in report:
        print('replay: ' + ', '.join(f'{k}={v}' for k, v in report['replay'].items())
              + (' -> PASS' if report['passed'] else ' -> FAIL'))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
