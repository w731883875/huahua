"""Check captured choices against logged confirmations without guessing IDs."""
from __future__ import annotations


def brush_coverage(choices, confirmations=(), *, closed=False):
    records = {r['choice_id']: r for r in choices if r.get('choice_id')}
    timestamps = sorted({float(e['ts']) for e in confirmations if e.get('ts') is not None})
    matched, missing, used = [], [], set()
    for ts in timestamps:
        candidates = [r for r in records.values()
                      if any((r.get(k) or {}).get('ts') == ts
                             for k in ('game_log_confirmation', 'game_log_observation'))]
        if not candidates:
            # A category may already be confirmed from the next effect page
            # before its log arrives. Only one overlapping captured episode fits.
            candidates = [r for r in records.values() if r.get('closed_at') is not None
                          and r.get('observed_at', float('inf')) <= ts <= r['closed_at'] + .15
                          and abs(r['closed_at'] - ts) <= 5 and r.get('stage') != 'unknown']
        confirmed = [r for r in candidates if r.get('status') == 'confirmed'
                     and (r.get('stage') == 'direction' or r.get('brush_effect_id') is not None)]
        if len(candidates) == len(confirmed) == 1 and confirmed[0]['choice_id'] not in used:
            used.add(confirmed[0]['choice_id'])
            matched.append({'ts': ts, 'choice_id': confirmed[0]['choice_id'],
                            'stage': confirmed[0]['stage']})
        else:
            missing.append({'ts': ts, 'choice_ids': [r['choice_id'] for r in candidates],
                            'reason': 'conflicting_choices' if len(candidates) > 1 or confirmed else
                                      'unconfirmed_choice' if candidates else 'no_captured_choice'})
    effects = [r for r in records.values() if r.get('stage') == 'effect' and r.get('status') == 'confirmed']
    return {'closed': closed, 'status': 'incomplete' if missing else
            'logged_confirmations_covered' if timestamps else 'unverified',
            'logged_confirmations': len(timestamps), 'matched_confirmations': len(matched),
            'confirmed_effects': len(effects), 'effect_ids': [r.get('brush_effect_id') for r in effects],
            'matched': matched, 'unmatched': missing}


def choice_summary(session, choices, confirmations=(), *, closed=False):
    ordered = sorted((r for r in choices if r.get('session') == session),
                     key=lambda r: r.get('observed_at') or 0)
    confirmations = list(confirmations)
    return {'schema': 'brush-session-v1', 'session': session,
            'confirmations': confirmations,
            'coverage': brush_coverage(ordered, confirmations, closed=closed),
            'choices': ordered}


def archive_brush_sessions(payload, brush_records=None, summaries=None):
    """Final outcomes are separate from time-limited replay frames."""
    groups = {s: {} for s in payload.get('recorder_sessions', [])}
    saved = {s['session']: s for s in payload.get('brush_sessions', [])}
    for step in payload.get('steps', []):
        bundle = step.get('recording_evidence') or {}
        session = bundle.get('session')
        if session:
            choices = groups.setdefault(session, {})
            choices.update({r['choice_id']: r for r in (bundle.get('brush_choices') or {}).get('choices', [])})
    for session in set(groups) | set(saved):
        choices = groups.setdefault(session, {})
        current = (summaries or {}).get(session, saved.get(session, {}))
        choices.update({r['choice_id']: r for r in current.get('choices', []) if r.get('session') == session})
        choices.update({key: r for key, r in (brush_records or {}).items() if r.get('session') == session})
        saved[session] = choice_summary(session, choices.values(), current.get('confirmations', []),
                                        closed=bool((current.get('coverage') or {}).get('closed')))
    return list(saved.values())
