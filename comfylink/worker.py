"""Worker: claim relay jobs, run them on local ComfyUI, ship results to R2.

A job's lifecycle here mirrors the app's GenerationController, but headless and
driven by the relay instead of a user:

  claim → (stage input images) → submit to local ComfyUI → POLL ComfyUI's
  stable REST state (/history + /queue) until it finishes/errors/vanishes →
  /view bytes → presigned PUT to R2 → POST result. Cancellation is learned from
  the relay's progress response — on a single background beat that the relay
  HOLDS until a cancel arrives (see _job_heartbeat), so it lands within seconds
  instead of at the next scheduled beat.

Why poll REST instead of the websocket: the WS message format (which event
signals "done") changes across ComfyUI releases that users routinely install,
so a parser tuned to one version silently stops recognising completion on the
next and the job hangs. /history and /queue have been stable for years, so
reading completion from them keeps the worker version-independent. It also lets
us cancel PRECISELY (see _cancel_comfy) instead of issuing a global interrupt
that could kill a user's local generation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Optional
from uuid import uuid4

import aiohttp

from . import downloads, loras, tasks
from .auth import TokenAuth
from .comfy import ComfyClient, PromptRejected
from .config import RELAY_URL, STATE, detect_comfy_url
from .jobs import (
    apply_inputs,
    encode_output,
    extract_outputs,
    format_prompt_log,
    last_checkpoint,
    within_cap,
)
from .log import log
from .relay import (
    FOREIGN_QUEUE_UNKNOWN,
    MAX_IDLE_BEAT,
    RelayClient,
    RelayError,
    _idle_sleep_hint,
    _sleep_or_stop,
)
from .status import STATUS
from .sharing import refresh_shared_catalog, validate_shared_prompt

HEARTBEAT_INTERVAL = 25  # seconds
IDLE_RECHECK = 2  # seconds between "am I paired yet?" checks while unpaired

# JOB_HEARTBEAT_INTERVAL is the FLOOR on how often a claimed-but-not-yet-finished
# job re-pokes the relay's progress endpoint. It MUST stay well under the relay's
# reaper staleThreshold (5 min): the reaper marks any claimed/running job whose
# updated_at hasn't advanced for that long as failed, so a steady beat keeps a
# legitimately long generation alive forever.
#
# Since the "带取消等待的长轮询" change there is exactly ONE beat for a running job
# (_job_heartbeat; _run_prompt no longer beats inline), and it uses
# progress(wait=True): the relay bumps updated_at the moment the request ARRIVES
# and then holds it ~25s waiting for a cancel. So the beat's real cadence is set
# by the relay's hold, and this constant only serves as the floor for the case
# where the request comes back immediately — an OLD relay that doesn't know the
# `wait` field. Without that floor a rolled-back relay would turn the heartbeat
# into a tight request loop.
JOB_HEARTBEAT_INTERVAL = 20  # seconds (floor between beats)

# JOB_HEARTBEAT_RETRY is the backoff after a FAILED beat. A failure is logged and
# ignored (the result path reports real errors), but we must not retry instantly:
# a relay redeploy / network blip would otherwise become a hot loop against a
# struggling relay. Small enough that a healthy job's updated_at stays far from
# the reaper's 5-minute threshold across a short outage.
JOB_HEARTBEAT_RETRY = 5  # seconds to wait after a failed beat

# POLL_INTERVAL is how often _run_prompt re-reads ComfyUI's *scoped*
# /history/{prompt_id} while waiting for a job to finish. It is the dominant
# term in "ComfyUI finished" → "the app sees the image": whatever we pick here
# is the average detection lag we add on top of the render itself. The request
# is a localhost GET for a single prompt id (cheap, and cheap regardless of how
# much history the user has accumulated), so 0.25s is affordable and cuts ~0.4s
# of average lag versus the old 1s.
#
# ⚠️ This constant deliberately drives NOTHING but that one local GET:
#   * the relay beat / cancel pickup lives in its own task (_job_heartbeat) and
#     is paced by the relay's own hold — polling ComfyUI 4× faster must NOT mean
#     4× the traffic to the relay;
#   * /queue has its own, deliberately slower cadence (QUEUE_POLL_INTERVAL);
#   * every timeout below (OUTPUTS_GRACE, EXECUTION_BACKSTOP_TIMEOUT) is judged
#     against time.monotonic(), not against "how many times we looped", so
#     changing this value cannot silently change how long they last.
POLL_INTERVAL = 0.25  # seconds between local /history polls

# QUEUE_POLL_INTERVAL is how often _run_prompt additionally reads ComfyUI's
# /queue. That read answers only one question — "is our prompt still
# queued/running, or did it vanish (user hit interrupt / cleared the queue)?" —
# and unlike /history/{id} it is NOT scoped: ComfyUI serialises every queued
# entry, prompt graphs included, so a user sitting on a deep local queue makes
# it a multi-MB response on the same event loop that is driving their render.
# Detecting a vanished prompt a fraction of a second sooner buys nothing (it is
# already an error path), so this stays at the historical 1s cadence while the
# cheap /history poll speeds up. Every /queue read is skipped, never batched:
# an un-read window simply means "assume still running", which is what the
# previous iteration concluded anyway.
QUEUE_POLL_INTERVAL = 1.0  # seconds between local /queue polls

# OUTPUTS_GRACE handles ComfyUI Issue #11540: status can flip to
# completed/success a beat BEFORE the outputs are written into /history. If we
# grabbed outputs the instant we saw "completed" we'd sometimes get an empty
# set, so once completion is observed we keep polling (up to this long) for the
# outputs to materialise before handing off to _collect_outputs.
OUTPUTS_GRACE = 5.0  # seconds to wait for lagging outputs after "completed"

# UPLOAD_CONCURRENCY caps how many collected outputs upload to R2 at once. The
# local→R2 uplink is the bottleneck for multi-image batches, so a small fan-out
# (sign_upload + put_object per output) meaningfully cuts wall time; the cap
# keeps it a steady parallelism that a slow/thin connection can sustain without
# exhausting its connection slots.
UPLOAD_CONCURRENCY = 4  # max outputs uploading to R2 concurrently

# EXECUTION_BACKSTOP_TIMEOUT is a conservative last-resort cap: if a prompt sits
# in ComfyUI's running queue this long without ever completing, we give up on it
# and report failed(error_code='execution_stalled') so the worker is freed for
# the next claim. Crucially we do NOT issue a global /interrupt here — a stuck
# poll must never kill a user's local generation; the relay's reaper plus the
# next process restart's orphan sweep reconcile the abandoned job. The window is
# intentionally generous (30 min) so it only ever trips on a genuinely wedged
# ComfyUI, never on a slow-but-healthy render. Measured against time.monotonic()
# from the moment we submit, so it is 30 minutes of real time whatever
# POLL_INTERVAL is set to.
EXECUTION_BACKSTOP_TIMEOUT = 30 * 60  # seconds before abandoning a wedged prompt

# REVOKED_CONFIRM_STRIKES is the depth-in-defence guard against a transient
# 401/403 mis-unpairing a still-valid device. A revoke is *local and permanent*
# (STATE.remove_pairing drops the pairing for good), so we must be sure before we
# pull the trigger. The relay's root fix already maps a transient DB error to
# 503 and only returns 401 when the device is GENUINELY gone (ErrNotFound), so a
# single 401 *should* be a real revoke — but a relay redeploy/restart can still
# briefly surface a stray 401/403. This is the second line of defence: we require
# this many CONSECUTIVE auth rejections (a successful register in between resets
# the count) before believing the device was truly unpaired.
#
# ⭐ 计数 AND 时长,两个都要够。原来是 3 次 × 固定 5s 退避 —— 也就是说从第一次
# 拒绝到永久解绑只跨了 ~10 秒真实时间,而它要防的那件事(Render 重新部署造成的
# 不可用)是【几十秒】。确认窗口比故障窗口还短,等于没防。现在退避按 strike 递增
# (见 _REVOKE_STRIKE_BACKOFF),4 次拒绝跨 ≥65 秒,稳稳盖过一次部署重启;真解绑
# 也就慢了 ~1 分钟才在面板上消失,而解绑本身是 App 端发起的、罕见的用户动作,
# 插件这边晚一分钟收摊没有任何代价。
REVOKED_CONFIRM_STRIKES = 4

# 第 N 次连续拒绝之后等多久再试(秒);超出长度就一直用最后一个值。
# 前面短、后面长:真解绑的第一拍要快点确认(别让面板一直转),而拖到后面的
# 那几拍才是用来「熬过部署窗口」的。
_REVOKE_STRIKE_BACKOFF = (5, 15, 45, 60)


def _revoke_backoff(strike: int) -> int:
    """Seconds to wait after the `strike`-th (1-based) consecutive auth rejection."""
    if strike < 1:
        strike = 1
    return _REVOKE_STRIKE_BACKOFF[min(strike, len(_REVOKE_STRIKE_BACKOFF)) - 1]

# PLUGIN_TOO_OLD_RETRY is the backoff after the relay refuses to serve this
# plugin version (403 + error_code "plugin_too_old"). Deliberately much longer
# than the 5s generic-error retry: a blocked plugin can do nothing useful, so it
# must not hammer the relay. We DO keep retrying (rather than giving up) so that
# rolling the relay's `min` back — or the user updating the files in place —
# recovers on its own without a ComfyUI restart.
PLUGIN_TOO_OLD_RETRY = 60  # seconds between re-register attempts while blocked

# The relay's fixed contract for the "your plugin is too old" refusal.
PLUGIN_TOO_OLD_CODE = "plugin_too_old"


class _Revoked(Exception):
    """Device token no longer valid (unpaired from the app)."""


class _PluginTooOld(Exception):
    """The relay refuses to serve this plugin version (403 plugin_too_old).

    DELIBERATELY a different exception from _Revoked: a revoke is destructive
    (STATE.remove_pairing, permanent), while being too old is a *temporary,
    recoverable* server-side policy that says nothing about whether this device
    is still paired. Conflating the two would self-destruct a perfectly valid
    pairing within seconds of the relay raising its minimum version.
    """

    def __init__(self, min_version: str = "", update_url: str = ""):
        self.min_version = min_version
        self.update_url = update_url
        super().__init__(
            "relay refuses this plugin version"
            + (f" (requires v{min_version} or newer)" if min_version else "")
        )


class _TooOldLatch:
    """Per-pairing signal: "the heartbeat learned we are blocked".

    Why this exists: the relay's version gate lives on register + heartbeat, NOT
    on the hot /v1/jobs/claim long-poll (gating claim would cost a DB read per
    poll and add a fail-open surface). So an already-registered, always-on
    ComfyUI would otherwise keep claiming jobs forever after the operator raises
    the minimum version — the block would only bite on the next process restart.
    The heartbeat loop arms this latch and stops beating; the claim loop reads it
    at the top of each iteration and unwinds into _serve_pairing's existing
    _PluginTooOld handler (pairing kept, STATUS set, long backoff, re-register).

    One instance per _serve_pairing call, so pairings never interfere; cleared on
    every successful register so recovery (operator rolls `min` back) works.
    Not thread-safe by design — a single pairing's loops are one event loop's
    tasks, and every access is a plain attribute read/write with no await in
    between.
    """

    def __init__(self) -> None:
        self._blocked: Optional[_PluginTooOld] = None

    def arm(self, e: _PluginTooOld) -> None:
        self._blocked = e

    def clear(self) -> None:
        self._blocked = None

    @property
    def armed(self) -> bool:
        return self._blocked is not None

    def check(self) -> None:
        """Raise _PluginTooOld if armed; no-op otherwise."""
        if self._blocked is not None:
            raise _PluginTooOld(self._blocked.min_version, self._blocked.update_url)


def _as_plugin_too_old(e: RelayError) -> Optional[_PluginTooOld]:
    """_PluginTooOld built from a 403 + error_code "plugin_too_old"; else None.

    Pure + separately testable. Every place that maps a 403 onto _Revoked MUST
    consult this first, so a version block can never be counted as an auth
    rejection (i.e. never becomes a revoke strike).
    """
    if e.status != 403 or getattr(e, "code", "") != PLUGIN_TOO_OLD_CODE:
        return None
    p = getattr(e, "payload", None) or {}
    return _PluginTooOld(
        str(p.get("min_version") or ""),
        str(p.get("update_url") or ""),
    )


class JobCanceled(Exception):
    pass


class JobFailed(Exception):
    def __init__(self, message: str, error_code: str = ""):
        self.message = message
        # Optional machine-readable code propagated to the relay result so the
        # app can branch on it (e.g. 'execution_stalled' for the no-activity
        # watchdog). Empty for plain ComfyUI execution errors.
        self.error_code = error_code
        super().__init__(message)


class Worker:
    """Runs a single relay job against local ComfyUI. One job at a time."""

    def __init__(self, relay: RelayClient, comfy: ComfyClient):
        self.relay = relay
        self.comfy = comfy

    async def handle_job(self, job: dict) -> str:
        """Run a job to a terminal state, reporting the result to the relay.

        Returns the final status string (for tests/logging).
        """
        job_id = job["id"]
        # 取消信号:心跳任务是唯一的观察者,_run_prompt 是唯一的消费者。一旦置位就
        # 永远置位(粘性)—— 后续心跳失败也绝不清掉它。
        canceled = asyncio.Event()
        # Background heartbeat: the job's ONLY channel to the relay while it runs.
        # It re-pokes progress with a fixed (0, 0) "running" beat so the job's
        # updated_at advances through the long collect/upload phase too and the
        # relay reaper never mistakes a healthy plugin for a dead one — and, since
        # it goes out with wait=True, the SAME request is what learns about a
        # cancel (the relay holds it until one arrives). Cancelled in finally —
        # the task is bounded to this job's lifetime and never leaks.
        hb = asyncio.create_task(self._job_heartbeat(job_id, canceled, shared=bool(job.get("share_id"))))
        try:
            if job.get("share_id"):
                # The global plugin worker lock and ComfyUI's native FIFO queue
                # remain the execution authority. Never submit with front=True.
                while True:
                    if canceled.is_set():
                        raise JobCanceled()
                    queue = await self.comfy.queue()
                    if not queue.get("queue_running") and not queue.get("queue_pending"):
                        break
                    await asyncio.sleep(1)
                try:
                    await refresh_shared_catalog(self.relay, job.get("backend_id", ""))
                    validate_shared_prompt(job, await self.comfy.object_info())
                except ValueError:
                    raise JobFailed("Shared workflow changed. Ask the owner to sync workflows.",
                                    error_code="shared_workflow_changed") from None
                if canceled.is_set():
                    raise JobCanceled()
                await self.relay.start_shared_job(job_id)
            prompt = dict(job.get("api_prompt") or {})
            inputs = job.get("inputs") or []
            await self._stage_inputs(prompt, inputs)
            # 提交前把最终提示词原文打进本地日志。排查「提示词管理器输出对不对」时,
            # 这是唯一能看到终点实际收到了什么的地方 —— 预设树 → token → 触发词 →
            # 中继 → 这里,中间哪一环出错,用户看到的都只是「图不对」。
            # ⛔ 只进用户自己机器上的 ComfyUI 控制台,绝不上报中继。
            # 打在 _stage_inputs 之后:那一步只改图片输入的文件名,不动文本,而这里
            # 是 prompt 交给 ComfyUI 之前的最后一站。
            log.info("%s", format_prompt_log(job_id, prompt))
            await self.relay.progress(job_id, "running", 0, 0)
            prompt_id = await self._run_prompt(job_id, prompt, canceled)
            max_bytes = int(job.get("max_output_bytes") or 0)
            output_format = job.get("output_format") or "png"
            images, total = await self._collect_outputs(
                prompt_id, output_format, prompt)
            if not within_cap(total, max_bytes):
                await self.relay.result(
                    job_id, "failed", [], "output exceeds your plan",
                    error_code="output_too_large", total_bytes=total,
                )
                log.warning(
                    "job %s output %.1f MB exceeds cap %.1f MB — skipped upload",
                    job_id, total / 1048576, max_bytes / 1048576,
                )
                return "failed"
            uploaded = await self._upload_outputs(job_id, images)
            await self.relay.result(job_id, "done", uploaded, total_bytes=total)
            log.info("job %s done (%d image(s), %.1f MB)", job_id, len(uploaded), total / 1048576)
            return "done"
        except JobCanceled:
            await self.relay.result(job_id, "canceled", [], "canceled")
            log.info("job %s canceled", job_id)
            return "canceled"
        except JobFailed as e:
            await self.relay.result(job_id, "failed", [], e.message,
                                    error_code=e.error_code)
            log.warning("job %s failed: %s", job_id, e.message)
            return "failed"
        except Exception as e:  # noqa: BLE001 - never let one job kill the loop
            await _safe_fail(self.relay, job_id, str(e))
            log.exception("job %s errored", job_id)
            return "failed"
        finally:
            # Stop the heartbeat before this job's result lands; await the cancel
            # so no orphaned task survives into the next claim.
            hb.cancel()
            try:
                await hb
            except asyncio.CancelledError:
                pass

    async def _job_heartbeat(self, job_id: str, canceled: asyncio.Event, *, shared: bool = False) -> None:
        """The running job's single relay channel: keep-alive AND cancel pickup.

        Each beat is progress(wait=True) with a fixed (0, 0) "running" payload —
        we no longer report real progress numbers (the app renders a spinner +
        elapsed time, not a bar). The relay bumps updated_at the moment the
        request ARRIVES (so the reaper keeps seeing a live job through a long
        generation and the whole collect/upload phase) and then HOLDS the request
        ~25s waiting for a cancel. That makes the beat its own rhythm — no fixed
        sleep needed — and drops the cancel latency from "up to one beat
        interval" to seconds.

        On a cancel we set the (sticky) event and STOP beating: the relay would
        answer every subsequent wait immediately (cancel is already set), which
        would turn this loop into a hot request loop. The remaining work is short
        — _run_prompt sees the event within one local poll, cancels our prompt,
        and handle_job posts the terminal result.

        A failed beat is logged and ignored (the result path reports real
        errors), but with a JOB_HEARTBEAT_RETRY backoff so a relay/network blip
        can't become a tight retry loop. And when a beat returns EARLY without a
        cancel — an old relay that ignores the `wait` field — we top the wait up
        to JOB_HEARTBEAT_INTERVAL for the same reason.
        """
        while True:
            started = time.monotonic()
            try:
                r = await self.relay.progress(job_id, "running", 0, 0, wait=True)
            except Exception as e:  # noqa: BLE001 - keep beating; result path reports real errors
                if shared and getattr(e, "status", 0) in (401, 403, 404):
                    canceled.set()
                    return
                log.debug("job %s heartbeat error: %s", job_id, e)
                await asyncio.sleep(JOB_HEARTBEAT_RETRY)
                continue
            if r.get("cancel"):
                canceled.set()
                log.info("job %s: relay requested cancel", job_id)
                return
            # Floor between beats (see JOB_HEARTBEAT_INTERVAL): with a relay that
            # honours `wait` this sleep is skipped entirely — the hold already
            # paced us.
            elapsed = time.monotonic() - started
            if elapsed < JOB_HEARTBEAT_INTERVAL:
                await asyncio.sleep(JOB_HEARTBEAT_INTERVAL - elapsed)

    async def _stage_inputs(self, prompt: dict, inputs: list[dict]) -> None:
        if not inputs:
            return
        key_to_name: dict[str, str] = {}
        for inp in inputs:
            url = inp.get("url")
            if not url:
                continue
            data = await self.relay.get_object(url)
            up = await self.comfy.upload_image(inp.get("name") or "input.png", data)
            key_to_name[inp.get("r2_key", "")] = up.get("name") or inp.get("name", "")
        apply_inputs(prompt, inputs, key_to_name)

    async def _run_prompt(self, job_id: str, prompt: dict,
                          canceled: Optional[asyncio.Event] = None) -> str:
        """Submit the prompt and watch ComfyUI's REST state until it terminates.

        A prompt ComfyUI refuses outright (400 from /prompt — typically a model
        the workflow names that is no longer installed) never reaches the loop:
        it becomes a JobFailed carrying the diagnosis, see PromptRejected.

        Version-independent: instead of parsing websocket frames (whose format
        drifts across ComfyUI releases) we poll the stable /history and /queue
        endpoints. Each iteration decides the job's fate:

          * /history has our prompt with status_str == "error"  -> JobFailed
            carrying (message, error_code) from _history_failure — today
            "execution_error" (a node raised; the message now names the node)
            or "interrupted" (ComfyUI logged execution_interrupted). If the
            interrupt was OURS (`canceled` set) it becomes JobCanceled instead.
          * /history has our prompt with outputs                 -> return pid
          * /history says "completed" but outputs are still empty (#11540) ->
            keep polling up to OUTPUTS_GRACE, then return pid anyway (and let
            _collect_outputs surface "no valid output")
          * not in /history but present in /queue (running/pending) -> keep going
          * in NEITHER /history NOR /queue -> the prompt was interrupted/deleted
            on ComfyUI (a user hit interrupt in their browser, or an external
            queue clear) -> JobFailed(error_code="interrupted"), reported within
            seconds instead of waiting out any long timeout — unless `canceled`
            is set, in which case it was OUR interrupt and this is a JobCanceled
          * still running past EXECUTION_BACKSTOP_TIMEOUT -> JobFailed(
            error_code="execution_stalled") WITHOUT a global interrupt

        This loop touches ONLY the local ComfyUI — it makes no relay request at
        all. Two independent cadences, deliberately NOT one loop counter:

          * POLL_INTERVAL (0.25s) — the scoped, cheap /history/{id} read that
            actually decides "is it done"; the thing worth making fast.
          * QUEUE_POLL_INTERVAL (1s) — the unscoped /queue read, only needed for
            the "did it vanish" error path, kept at its historical rate so a
            faster loop cannot multiply the load on the user's ComfyUI.

        The relay side lives entirely in _job_heartbeat, which runs as its own
        task: it keeps the job's updated_at fresh AND, because its beat is a
        wait-for-cancel long-poll, learns about a cancel within seconds. All this
        loop does is read the `canceled` event it sets — so relay traffic per
        running job is one held request, whatever the local poll rate is.

        Every deadline below is judged against time.monotonic(), never against
        an "elapsed += POLL_INTERVAL" accumulator, so the poll rate is free to
        change without moving any timeout (an accumulator also silently drifts
        long, since it ignores the per-request latency it never counts).

        A cancel is honoured by cancelling ONLY our prompt (see _cancel_comfy) —
        never a blanket interrupt that could kill a user's local generation.
        """
        if canceled is None:
            # No cancel channel wired (no heartbeat running) → an event nobody
            # ever sets, so the check below is a cheap no-op.
            canceled = asyncio.Event()
        client_id = str(uuid4())
        try:
            prompt_id = await self.comfy.submit(prompt, client_id)
        except PromptRejected as e:
            # ComfyUI refused the prompt outright. Carry its diagnosis (today:
            # error_code "model_not_found" when the workflow names a model this
            # machine no longer has) through to the relay result so the app can
            # name the model instead of showing raw JSON. A rejection we could
            # NOT diagnose arrives with error_code "" and reports exactly as it
            # always did.
            raise JobFailed(e.message, error_code=e.error_code) from e

        # ⭐ 从这里到本函数返回,正好是「这个 prompt 有可能出现在 ComfyUI 队列里」的
        # 全部窗口(返回时它已经落进 /history 了)。心跳上报「别人占了多少」时要拿它
        # 把自己减掉 —— 见 _OUR_PROMPTS 上那段。**必须放在 try/finally 里**:任何
        # 出口(完成/失败/取消/超时)都得摘掉,否则一个残留的 id 会让后续所有心跳把
        # 别人的一个任务误当成我们的,把机器说得比实际更闲。
        _OUR_PROMPTS.add(prompt_id)
        try:
            return await self._await_prompt(job_id, prompt_id, canceled)
        finally:
            _OUR_PROMPTS.discard(prompt_id)

    async def _await_prompt(self, job_id: str, prompt_id: str,
                            canceled: asyncio.Event) -> str:
        """Poll ComfyUI until this prompt finishes/errors/vanishes. See _run_prompt."""
        started = time.monotonic()      # submit time; the backstop counts from here
        next_queue = started            # ≤ now → the first "missing" poll reads /queue
        completed_at: Optional[float] = None  # when ComfyUI said done (outputs lagging)

        while True:
            now = time.monotonic()
            if canceled.is_set():
                # The heartbeat picked up the relay's cancel. Cancel PRECISELY
                # (pending → targeted queue delete, running → interrupt; see
                # _cancel_comfy) and unwind — never a blanket interrupt.
                await self._cancel_comfy(prompt_id)
                raise JobCanceled()
            hist = await self.comfy.history(prompt_id)
            entry = hist.get(prompt_id)
            if entry is not None:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    message, code = _history_failure(status)
                    # Traceback/current_inputs go to the USER'S console only —
                    # never to the relay (paths + prompt text). See
                    # _history_failure.
                    detail = _history_debug(status)
                    if detail:
                        log.warning("job %s: ComfyUI traceback:\n%s", job_id, detail)
                    # ⭐ CANCEL BEATS FAILURE. `canceled` can flip at any await
                    # above (the heartbeat sets it from its own task), so by the
                    # time we read this block the interrupt recorded in /history
                    # may well be the one WE asked for. Reporting that as
                    # "failed" is how a cancel shows up in the app as an error.
                    if code == INTERRUPTED and canceled.is_set():
                        raise JobCanceled()
                    raise JobFailed(message, error_code=code)
                if entry.get("outputs"):
                    # Outputs are present — _collect_outputs takes it from here.
                    return prompt_id
                if status.get("completed") and completed_at is None:
                    # #11540: completed flipped true before outputs landed. Wait
                    # them out, then give up the grace and hand off regardless.
                    completed_at = now
            elif now >= next_queue:
                # Not in history. Only *now and then* (QUEUE_POLL_INTERVAL) do we
                # pay for the unscoped /queue read; in between we assume it is
                # still queued/running, exactly as the last read concluded.
                next_queue = now + QUEUE_POLL_INTERVAL
                q = await self.comfy.queue()
                if not _in_queue(q, prompt_id):
                    # Neither in history nor queued/running: the prompt was
                    # interrupted or deleted on ComfyUI out from under us.
                    # Same race as the history branch above — the /queue read is
                    # an await, and a cancel that lands during it is precisely
                    # what makes the prompt disappear.
                    if canceled.is_set():
                        raise JobCanceled()
                    raise JobFailed(_INTERRUPTED_MESSAGE,
                                    error_code=INTERRUPTED)

            if completed_at is not None and now - completed_at >= OUTPUTS_GRACE:
                # Outputs never materialised; return and let _collect_outputs
                # report the empty result as "no valid output".
                return prompt_id

            if now - started >= EXECUTION_BACKSTOP_TIMEOUT:
                # Wedged for too long. Abandon WITHOUT a global interrupt so we
                # never kill a user's local generation; the relay reaper / next
                # orphan sweep reconcile the row.
                log.warning(
                    "job %s: still running after %ds — abandoning (no interrupt)",
                    job_id, int(now - started),
                )
                raise JobFailed(
                    "ComfyUI execution exceeded the safety timeout",
                    error_code="execution_stalled",
                )

            await asyncio.sleep(POLL_INTERVAL)

    async def _cancel_comfy(self, prompt_id: str) -> None:
        """Cancel OUR prompt precisely, never killing a user's local generation.

        A global /interrupt stops whatever ComfyUI is *currently running*, so we
        only issue it once we've confirmed OUR prompt is the running one. A
        still-pending prompt is removed with the targeted POST /queue delete,
        which leaves a running job untouched. If the prompt is in neither list it
        has already finished/vanished — nothing to do.

        ⭐ WHOLLY best-effort. The queue READ was already guarded, but the
        queue_delete / interrupt calls were not: an exception there escaped
        _run_prompt, skipped the `except JobCanceled` in handle_job and landed
        in its generic handler, which reports the job FAILED. A cancel the user
        asked for must never surface as a failure — the worst honest outcome of
        a cancel we couldn't deliver is a job reported canceled while ComfyUI
        keeps rendering locally, which is exactly what the user sees today when
        the prompt has already left the queue.
        """
        try:
            q = await self.comfy.queue()
            if _queue_has(q, "queue_pending", prompt_id):
                await self.comfy.queue_delete([prompt_id])
            elif _queue_has(q, "queue_running", prompt_id):
                await self.comfy.interrupt()
            # else: not pending or running anymore — nothing to cancel.
        except Exception as e:  # noqa: BLE001 - cancellation is best-effort
            log.warning("could not cancel %s on ComfyUI: %s", prompt_id, e)

    async def _collect_outputs(
        self, prompt_id: str, output_format: str, job_prompt: dict | None = None
    ) -> tuple[list[dict], int]:
        """Fetch each output's bytes, optionally convert to WebP, and measure.

        Returns ``(items, total_bytes)`` where each item carries the (possibly
        converted) ``data``/``filename``/``content_type``/``media_type`` plus
        the original subfolder/type. WebP conversion happens BEFORE measuring so
        it actually helps the user fit under their cap; videos are never
        converted (encode_output skips them). No upload happens here.
        """
        history = await self.comfy.history(prompt_id)
        items: list[dict] = []
        total = 0
        for it in extract_outputs(history, prompt_id):
            raw = await self.comfy.view(it["filename"], it["subfolder"], it["type"])
            # job_prompt = staged 后的最终 API prompt(R-20 日志同源)——
            # comfylink XMP(workflow + 直通正负向)的主源;源图元数据只是兜底。
            data, filename, ct = encode_output(
                raw, it["filename"], output_format, it["media_type"],
                job_prompt=job_prompt,
            )
            total += len(data)
            items.append({"data": data, "filename": filename, "content_type": ct,
                          "subfolder": it["subfolder"], "type": it["type"],
                          "media_type": it["media_type"]})
        return items, total

    async def _upload_outputs(self, job_id: str, items: list[dict]) -> list[dict]:
        """Upload already-collected output bytes to R2; return relay payloads.

        Each payload carries ``media_type`` ("image"|"video") and the resolved
        ``content_type`` so the relay/app can render images vs videos correctly.

        Uploads run concurrently (bounded by UPLOAD_CONCURRENCY) since the R2
        uplink dominates a multi-image batch's wall time. The returned list is
        gathered in ``items`` order — the app renders outputs in sequence, so it
        must never be reordered. Failure semantics are unchanged: any single
        sign_upload/put_object exception propagates out (gather's default), and
        handle_job's except turns it into a failed result.
        """
        sem = asyncio.Semaphore(UPLOAD_CONCURRENCY)

        async def upload_one(it: dict) -> dict:
            async with sem:
                ct = it["content_type"]
                key, url = await self.relay.sign_upload(
                    job_id, "output", it["filename"], ct)
                await self.relay.put_object(url, it["data"], ct)
                return {"r2_key": key, "filename": it["filename"],
                        "subfolder": it["subfolder"], "type": it["type"],
                        "media_type": it["media_type"], "content_type": ct}

        # Tasks are built in items order, and gather preserves that order, so the
        # returned payloads stay aligned with the input regardless of completion
        # order. return_exceptions defaults to False → first error propagates.
        return await asyncio.gather(*(upload_one(it) for it in items))


def _queue_has(q: dict, key: str, prompt_id: str) -> bool:
    """True if prompt_id appears in the given /queue section.

    ComfyUI returns each section as a list of entries whose prompt id sits at
    index 1: ``"queue_running": [[number, "<pid>", ...], ...]``. Robust to
    short/odd rows. Pure + separately testable.
    """
    for entry in q.get(key) or []:
        if isinstance(entry, (list, tuple)) and len(entry) > 1 and entry[1] == prompt_id:
            return True
    return False


def _in_queue(q: dict, prompt_id: str) -> bool:
    """True if prompt_id is anywhere in ComfyUI's running OR pending queue."""
    return (_queue_has(q, "queue_running", prompt_id)
            or _queue_has(q, "queue_pending", prompt_id))


EXECUTION_ERROR = "execution_error"      # a node raised while executing
INTERRUPTED = "interrupted"              # the run was interrupted, not broken

# The generic message, kept BYTE-IDENTICAL to what shipped before: it is what
# users on older plugins are seeing right now, and the app's text-matching
# fallbacks are calibrated against the strings the plugin actually emits.
_GENERIC_EXECUTION_ERROR = "ComfyUI reported an execution error"
_INTERRUPTED_MESSAGE = "job was interrupted on ComfyUI"

_MAX_DETAIL_CHARS = 400  # bound on the exception text we forward (cf. jobs._plain)


def _history_messages(status: dict) -> list[tuple[str, dict]]:
    """Normalise ``status.messages`` into ``[(event_name, payload), ...]``.

    ComfyUI's canonical shape is a list of ``[event_name, payload]`` pairs, but
    that is NOT a contract we control and it has been observed to vary:

      * the key is missing entirely (older / forked builds only write
        ``status_str``)                                      -> []
      * the whole block is serialised as a dict
        ``{"execution_error": {...}}``                       -> its items
      * an entry is a bare string, a 1-element list, or has a non-dict payload
                                                             -> skipped/normalised

    NEVER raises and never returns a non-dict payload, so every caller can read
    payload keys without guarding. Pure => testable without a ComfyUI.
    """
    raw = status.get("messages")
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        items = [(m[0], m[1]) for m in raw
                 if isinstance(m, (list, tuple)) and len(m) >= 2]
    else:
        return []
    out: list[tuple[str, dict]] = []
    for name, payload in items:
        if isinstance(name, str):
            out.append((name, payload if isinstance(payload, dict) else {}))
    return out


def _first_text(payload: dict, *keys: str) -> str:
    """First key whose value is a non-blank string (after str()/strip()); "" if none.

    ⚠️ Deliberately NOT ``a or b``: ComfyUI does emit ``exception_message: ""``,
    and an ``or`` chain over the raw values falls all the way through to the
    generic message even when a perfectly good ``exception_type`` sits right
    next to it.
    """
    for k in keys:
        v = payload.get(k)
        if v is None or isinstance(v, (dict, list, tuple)):
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


def _node_label(payload: dict) -> str:
    """"KSampler (#12)" / "KSampler" / "#12" / "" from an execution_error payload.

    ``node_type`` is the single most useful field ComfyUI hands us and it was
    being thrown away: "which node blew up" turns an opaque Python exception
    into something a user can act on. ``node_id`` disambiguates when a workflow
    has several nodes of the same type.
    """
    node_type = _first_text(payload, "node_type")
    node_id = _first_text(payload, "node_id")
    if node_type and node_id:
        return f"{node_type} (#{node_id})"
    if node_type:
        return node_type
    return f"#{node_id}" if node_id else ""


def _history_failure(status: dict) -> tuple[str, str]:
    """A /history ``status_str == "error"`` block -> ``(message, error_code)``.

    ⭐ Why this replaced the old ``_history_error`` (2026-08-07, production
    metrics): 5 failures across 5 users landed on the bare generic string with
    an EMPTY error_code, so neither the user nor the app learned anything. Two
    separate causes, both fixed here:

      1. the block's event is ``execution_interrupted``, not
         ``execution_error`` — a user hitting interrupt in their browser, or
         our own /interrupt (see Worker._cancel_comfy). That payload has no
         ``exception_message`` at all, so the old loop matched nothing. It is
         also NOT a failure: it gets INTERRUPTED, the same code the
         vanished-from-queue path already reports, and _run_prompt turns it into
         a cancel outright when the cancel was ours.
      2. the ``execution_error`` payload's neighbouring fields (``node_type`` /
         ``node_id``) were discarded, leaving only a raw Python exception.

    ``traceback`` and ``current_inputs`` stay LOCAL on purpose. They are logged
    to the user's own ComfyUI console (see _run_prompt) but never uploaded: a
    traceback embeds absolute paths from the user's disk, and current_inputs can
    embed their prompt text. Neither belongs in a relay row.

    Both codes are new on this path and the app may not know them yet. That is
    safe by construction: an unrecognised code falls through the app's switch to
    the same generic display it uses today, showing ``message`` — which is now
    strictly more informative than the string it replaced.

    Pure. NEVER raises: any unexpected shape degrades to
    ``(_GENERIC_EXECUTION_ERROR, EXECUTION_ERROR)``.
    """
    messages = _history_messages(status)
    for name, payload in messages:
        if name == "execution_error":
            detail = _first_text(payload, "exception_message", "exception_type")
            if len(detail) > _MAX_DETAIL_CHARS:
                detail = detail[:_MAX_DETAIL_CHARS] + "…"
            label = _node_label(payload)
            if detail and label:
                return f"{label}: {detail}", EXECUTION_ERROR
            if detail:
                return detail, EXECUTION_ERROR
            if label:
                return f"{_GENERIC_EXECUTION_ERROR} in {label}", EXECUTION_ERROR
            return _GENERIC_EXECUTION_ERROR, EXECUTION_ERROR
    # No execution_error anywhere. An interrupt is the one other event that puts
    # status_str at "error", and it is a different KIND of outcome.
    for name, _payload in messages:
        if name == "execution_interrupted":
            return _INTERRUPTED_MESSAGE, INTERRUPTED
    # messages missing / unrecognised shape: same string as before, but now with
    # a code so the app can at least tell "ComfyUI broke" from "we broke".
    return _GENERIC_EXECUTION_ERROR, EXECUTION_ERROR


def _history_debug(status: dict) -> str:
    """The LOCAL-ONLY detail for the user's ComfyUI console: traceback + inputs.

    Never leaves the machine (see _history_failure). "" when there's nothing to
    add, so the caller can skip the log line entirely.
    """
    for name, payload in _history_messages(status):
        if name != "execution_error":
            continue
        tb = payload.get("traceback")
        if isinstance(tb, (list, tuple)):
            tb = "".join(str(x) for x in tb)
        return str(tb).strip() if tb else ""
    return ""


async def _safe_fail(relay: RelayClient, job_id: str, message: str) -> None:
    try:
        await relay.result(job_id, "failed", [], message)
    except Exception:  # noqa: BLE001
        pass


async def serve(stop: asyncio.Event | None = None) -> None:
    """Supervise one service task per pairing; idle (unpaired) when there are none.

    A single machine can be paired to several accounts at once — each pairing has
    its own backend_id and runs its own register/heartbeat/claim loop. All jobs
    share ONE global lock (one GPU → one generation at a time); whoever claims a
    job first gets the lock first (asyncio.Lock is FIFO-fair).

    Every IDLE_RECHECK seconds the supervisor reconciles: pairings in STATE with
    no running task get one; tasks whose pairing was removed (unpaired) get
    cancelled. Relay address is baked in; pairing is done from the ComfyUI panel.
    """
    comfy_url = detect_comfy_url()
    log.info("ComfyLink worker started (relay %s, comfy %s)", RELAY_URL, comfy_url)
    # A previous process that died mid-download left `ComfyLink/*.part` files
    # behind; they are never resumed (the relay's reaper already failed that
    # row), so sweep them before anything else. Best-effort: a surprise here
    # must not keep the worker from starting.
    try:
        await asyncio.to_thread(downloads.cleanup_parts)
    except Exception as e:  # noqa: BLE001
        log.warning("partial-download cleanup failed: %s", e)
    # One generation at a time on the single local GPU, shared fairly across all
    # paired accounts.
    job_lock = asyncio.Lock()
    # Per-process "swept orphans once" set, keyed by backend_id (see
    # _abandon_orphans). Shared across reconnects so each backend is swept exactly
    # once per process — never again on a later reconnect (which would kill a job
    # that is genuinely running by then). The plugin owns this rather than the
    # relay's reaper because we re-register + heartbeat immediately on restart, so
    # the reaper's "job stale AND backend offline" double-check never holds.
    swept: set[str] = set()
    tasks: dict[str, asyncio.Task] = {}
    async with aiohttp.ClientSession() as session:
        try:
            while not _stopped(stop):
                _reconcile(tasks, job_lock, session, comfy_url, stop, swept)
                if not tasks:
                    # No pairings → the machine is idle/unpaired.
                    STATUS.set(state="unpaired", active=False, error="")
                await asyncio.sleep(IDLE_RECHECK)
        finally:
            for t in tasks.values():
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks.values(), return_exceptions=True)


def _reconcile(tasks: dict, job_lock: asyncio.Lock, session, comfy_url,
               stop: asyncio.Event | None, swept: set) -> None:
    """Bring the running task set in line with STATE.pairings.

    Reaps finished tasks, cancels tasks whose pairing was removed, and starts a
    task for any pairing that lacks one. A pairing that revoked itself has already
    removed itself from STATE (so it is not restarted); a task that crashed
    unexpectedly while its pairing still exists IS restarted (resilience).
    """
    wanted = {pr.backend_id: pr for pr in STATE.pairings}
    # Reap finished tasks (surfacing unexpected crashes); they may be restarted
    # below if their pairing still exists.
    for bid in list(tasks):
        t = tasks[bid]
        if t.done():
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    log.warning("pairing %s task exited unexpectedly: %s", bid, exc)
            del tasks[bid]
    # Cancel tasks whose pairing is gone (unpaired).
    for bid in list(tasks):
        if bid not in wanted:
            tasks[bid].cancel()
            del tasks[bid]
    # Start a task for every pairing that lacks one.
    for bid, pr in wanted.items():
        if bid not in tasks:
            tasks[bid] = asyncio.create_task(
                _serve_pairing(pr, job_lock, session, comfy_url, stop, swept)
            )


async def _serve_pairing(pairing, job_lock: asyncio.Lock, session, comfy_url,
                         stop: asyncio.Event | None, swept: set) -> None:
    """Serve one pairing (one backend_id) until it is unpaired or stop is set.

    Registers, sweeps this backend's orphans once, then claims+runs jobs under
    the shared job_lock. A 401/403 from the relay usually means the account
    unpaired this device — but because unpairing is local + permanent, we don't
    act on a single rejection: we require REVOKED_CONFIRM_STRIKES *consecutive*
    401/403s (a successful register resets the count) before removing the pairing
    and returning (the supervisor won't restart it). This absorbs any stray
    transient 401/403 (e.g. during a relay redeploy) while a genuine revoke still
    lands after N tries. Transient errors are logged and retried; one pairing's
    failure never tears down the others.

    A 403 carrying error_code "plugin_too_old" is handled SEPARATELY and never
    counts as an auth rejection: the pairing is kept, no strike is recorded, the
    panel shows a loud "update the plugin" bar, and we retry on a long backoff.
    """
    relay = RelayClient(session, RELAY_URL, TokenAuth(pairing))
    comfy = ComfyClient(session, comfy_url)
    worker = Worker(relay, comfy)
    bid = pairing.backend_id
    # Consecutive 401/403 auth-rejection count for the strike-based unpair
    # confirmation (see REVOKED_CONFIRM_STRIKES). Reset to 0 on every successful
    # register below so unrelated blips never compound into a false unpair.
    revoked_strikes = 0
    # Per-pairing "the heartbeat saw a version block" latch (see _TooOldLatch):
    # the relay gates register + heartbeat but not claim, so this is how a block
    # armed AFTER we registered reaches the claim loop.
    blocked = _TooOldLatch()
    while not _stopped(stop) and STATE.get_pairing(bid) is not None:
        hb = None
        try:
            STATUS.set(state="connecting", error="")
            await _register(relay, comfy, pairing)
            # A successful register proves auth is still valid → clear any strikes
            # accumulated from earlier transient 401/403 so they can't add up
            # across unrelated blips.
            revoked_strikes = 0
            # ...and proves the relay is serving this version again, so drop any
            # latched block (operator rolled `min` back / user updated in place)
            # and let the fresh heartbeat + claim loops below run normally.
            blocked.clear()
            # One-shot orphan sweep per backend, AFTER a successful register and
            # BEFORE claiming. The shared `swept` set guards against re-sweeping
            # on a later reconnect (which would kill a job that is live by then).
            if bid not in swept:
                await _abandon_orphans(relay, pairing, swept)
            # Reached ONLY after _register returned normally. A blocked plugin
            # raises _PluginTooOld out of _register above, so control never gets
            # here and NO job is ever claimed while blocked — the heartbeat loop
            # isn't started either. (_claim_loop additionally re-raises
            # _PluginTooOld if the relay starts blocking mid-loop — either from a
            # claim 403 or from the latch the heartbeat arms — which lands in the
            # handler below and stops claiming.)
            # 这两个循环之间唯一的一条线:心跳退避到几分钟一拍之后,自己没法知道
            # 「用户回来了」——claim 一直保持着较短的周期,总是先知道的那一个,
            # 由它把心跳叫起来去取下行信号。⛔ 挂在这里而不是 pairing 上:Pairing
            # 会被持久化进 comfylink_state.json,塞一个 asyncio.Event 进去会坏掉。
            wake_beat = asyncio.Event()
            hb = asyncio.create_task(
                _heartbeat_loop(relay, pairing, stop, blocked, comfy, wake_beat))
            await _claim_loop(relay, worker, pairing, job_lock, stop, blocked,
                              wake_beat)
        except asyncio.CancelledError:
            raise
        except _PluginTooOld as e:
            # NON-DESTRUCTIVE, on purpose. The relay refuses to serve this plugin
            # version; that says nothing about whether the device is still paired,
            # and the block may be a misjudgement or may be lifted (operator rolls
            # `min` back / user updates). So we:
            #   * NEVER call STATE.remove_pairing — the pairing survives forever,
            #     no matter how many times this fires;
            #   * NEVER touch revoked_strikes (neither += nor reset): a version
            #     block is orthogonal to auth, so it must not push the device
            #     toward an unpair, nor mask a genuine revoke by clearing strikes;
            #   * surface it loudly (red bar in the panel) and keep retrying on a
            #     long backoff so recovery is automatic, no restart needed.
            STATUS.set(
                state="error",
                error="Plugin too old — the relay stopped serving it. "
                      + (f"Update to v{e.min_version} or newer and restart ComfyUI."
                         if e.min_version else "Update the plugin and restart ComfyUI."),
                plugin_too_old=True,
                plugin_min_version=e.min_version,
                plugin_update_url=e.update_url,
            )
            log.warning(
                "relay refuses this plugin version (min %s) for pairing %s — "
                "pairing KEPT, no jobs will be claimed; retrying in %ds. "
                "Update the plugin (%s) and restart ComfyUI.",
                e.min_version or "?", bid, PLUGIN_TOO_OLD_RETRY,
                e.update_url or "https://github.com/huijiutian/ComfyUI-ComfyLink",
            )
            await asyncio.sleep(PLUGIN_TOO_OLD_RETRY)
        except _Revoked:
            # Second line of defence (relay already returns 503 for transient
            # errors, reserving 401 for a genuinely-missing device): don't unpair
            # on a single 401/403. Only after REVOKED_CONFIRM_STRIKES *consecutive*
            # rejections (any successful register above zeroes the count) do we
            # treat it as a real revoke and drop the pairing for good.
            revoked_strikes += 1
            if revoked_strikes >= REVOKED_CONFIRM_STRIKES:
                STATE.remove_pairing(bid)
                log.info(
                    "device unpaired — removing pairing %s (%s) after %d "
                    "consecutive auth rejections",
                    bid, pairing.account or "?", revoked_strikes,
                )
                return
            STATUS.set(error="auth rejected; retrying")
            wait = _revoke_backoff(revoked_strikes)
            log.warning(
                "pairing %s auth rejected (strike %d/%d), retrying in %ds",
                bid, revoked_strikes, REVOKED_CONFIRM_STRIKES, wait,
            )
            await asyncio.sleep(wait)
        except TypeError:
            # A TypeError here is a PROGRAMMING error (wrong signature, wrong
            # argument type), never a network blip — and the broad `except
            # Exception` below would treat it as one and retry it forever. That
            # is exactly how a signature drift between _claim_loop and a test's
            # stand-in turned into a silently hanging test suite instead of a
            # failing one; in production it is just as bad, a permanent 5s retry
            # loop that never makes progress and never says why.
            #
            # So: log it with a full traceback and let it out. The supervisor
            # (_reconcile) reaps the task, logs "task exited unexpectedly", and
            # restarts the pairing on the next IDLE_RECHECK tick — so this is
            # still self-healing, it is just LOUD instead of silent, and a test
            # driving _serve_pairing directly now fails immediately.
            log.exception(
                "pairing %s hit a programming error (not a transient fault) — "
                "letting it surface instead of retrying it forever", bid,
            )
            raise
        except Exception as e:  # noqa: BLE001 - isolate this pairing's failures
            STATUS.set(error=str(e))
            log.warning("pairing %s connection error: %s; retrying in 5s", bid, e)
            await asyncio.sleep(5)
        finally:
            if hb is not None:
                hb.cancel()
                try:
                    await hb
                except asyncio.CancelledError:
                    pass
                except Exception:  # noqa: BLE001
                    pass


async def _run_locked(job_lock: asyncio.Lock, worker: "Worker", job: dict) -> str:
    """Run one job while holding the global generation lock.

    The single local GPU runs one generation at a time; multiple accounts queue
    fairly on this lock (asyncio.Lock is FIFO). ``active`` is machine-level — set
    only while a job actually runs (lock held), so the panel shows "generating"
    whenever any account's job is on the GPU.
    """
    async with job_lock:
        STATUS.set(active=True)
        try:
            return await worker.handle_job(job)
        finally:
            STATUS.set(active=False)


async def _abandon_orphans(relay: RelayClient, pairing, swept: set) -> None:
    """Fail any zombie jobs left claimed/running on this pairing's backend.

    Called once per backend per process: a just-started worker is running zero
    jobs (ComfyUI's queue is in-memory and empty on launch), so anything the
    relay still has as claimed/running on this backend is a leftover from a run
    that was killed mid-job. We ask the relay to mark those failed and record the
    backend in ``swept`` so we never sweep it again — a later reconnect must not
    clear a job that is genuinely running by then. Failures (network blip, relay
    hiccup) leave the backend unswept so the NEXT reconnect retries; we swallow
    the exception so a failed sweep never tears down the serve loop.
    """
    try:
        n = await relay.abandon_jobs(pairing.backend_id)
    except Exception as e:  # noqa: BLE001 - best-effort; retry on next reconnect
        log.warning("orphan sweep failed (will retry on reconnect): %s", e)
        return
    swept.add(pairing.backend_id)
    if n > 0:
        log.info("cleared %d orphaned job(s) from a previous run (backend %s)",
                 n, pairing.backend_id)


# Input options that some nodes REGENERATE on every /object_info call, so they
# say nothing about whether this ComfyUI actually changed. Measured on a real
# user's install (2808 node types, two reads one second apart): three nodes made
# the whole snapshot look new every single time —
#
#   LayerUtility: TextImage / TextImage V2 -> variation_seed.default is the
#       current Unix timestamp, so it ticks once a second;
#   Cache Node -> conditioning_suffix.default / image_suffix.default are freshly
#       randomised per call ("3474403_cache" -> "96440706_cache").
#
# The fingerprint therefore ALWAYS said "changed": the skip-the-4MB-re-upload
# check never once skipped, and (since R-1.0.6-14) the app's "has the new
# snapshot landed?" test lost its meaning too. Neither has any symptom beyond
# quiet waste, which is why it survived this long.
#
# BLACKLIST, not whitelist — deliberately. The volatile fields are identified,
# and a whitelist would have to enumerate everything worth keeping, where an
# omission is the same class of silent failure we are fixing (we would stop
# noticing real changes). Adding a newly-discovered volatile option here is a
# one-line change; a whitelist that quietly drops something is not.
#
# ⛔ NEVER add the candidate list to this set, and never widen the filter to
# spec[0]. In /object_info an input is ``[<type or candidates>, {<options>}]``:
#
#     "ckpt_name": [["checkpoints/a.safetensors", "checkpoints/b.safetensors"],
#                   {"default": "...", "tooltip": "..."}]
#
# The installed models ARE spec[0]. Filtering them out would mean we could no
# longer tell that a user added or deleted a model — the exact problem
# R-1.0.6-14 exists to solve, and just as symptom-free as this bug was.
# TestModelListChangesAreAlwaysDetected guards that.
_VOLATILE_INPUT_OPTS = frozenset({"default"})


def _stable_view(oi: dict) -> dict:
    """``oi`` with the volatile input options dropped — for HASHING ONLY.

    The uploaded snapshot stays complete: the app renders parameter forms from
    ``default``, so it must keep receiving it. Only the fingerprint's input is
    narrowed.

    Returns a new structure that SHARES every untouched subtree with the
    original (no deep copy of a multi-MB blob) and never mutates it. Anything
    shaped unexpectedly is passed through untouched rather than dropped: this
    runs over third-party node definitions, and hashing something we failed to
    understand is far better than silently ignoring it.
    """
    if not isinstance(oi, dict):
        return oi
    return {name: _node_view(node) for name, node in oi.items()}


def _node_view(node):
    """One node definition with volatile options stripped from its inputs."""
    if not isinstance(node, dict):
        return node
    inputs = node.get("input")
    if not isinstance(inputs, dict):
        return node
    # Sections are required / optional / hidden — all of them carry input specs,
    # so all of them get filtered. Iterating whatever is actually there also
    # covers a section ComfyUI might add later.
    new_inputs = {}
    changed = False
    for section, entries in inputs.items():
        if not isinstance(entries, dict):
            new_inputs[section] = entries
            continue
        new_entries = {}
        for input_name, spec in entries.items():
            stripped = _spec_view(spec)
            changed = changed or stripped is not spec
            new_entries[input_name] = stripped
        new_inputs[section] = new_entries
    if not changed:
        return node
    new_node = dict(node)
    new_node["input"] = new_inputs
    return new_node


def _spec_view(spec):
    """One input spec with volatile keys dropped from its options dict.

    Only DIRECT dict elements of the spec are touched — that is where the
    options live. spec[0] (the type name, or the candidate list) is never a
    dict, so the installed-model enumeration cannot be reached from here.
    """
    if not isinstance(spec, (list, tuple)):
        return spec
    out = []
    changed = False
    for item in spec:
        if isinstance(item, dict) and not _VOLATILE_INPUT_OPTS.isdisjoint(item):
            out.append({k: v for k, v in item.items()
                        if k not in _VOLATILE_INPUT_OPTS})
            changed = True
        else:
            out.append(item)
    return out if changed else spec


def object_info_hash(oi: dict) -> str:
    """Stable content hash of an object_info snapshot.

    sort_keys makes it deterministic regardless of dict ordering, so an
    unchanged ComfyUI node set always hashes identically across restarts. Pure
    and side-effect-free => unit-testable on its own.

    Hashed over _stable_view, not the raw snapshot: a handful of third-party
    nodes rebuild their input ``default`` on every /object_info call, which used
    to make every snapshot look different (see _VOLATILE_INPUT_OPTS).
    """
    # Storage-format salt forces one refresh of legacy uncompressed snapshots.
    return hashlib.md5(
        b"metadata-gzip-v1\0" + json.dumps(_stable_view(oi), sort_keys=True,
                   separators=(",", ":")).encode()
    ).hexdigest()


async def _register(relay: RelayClient, comfy: ComfyClient, pairing) -> None:
    try:
        resp = await relay.register(pairing.backend_id, STATE.backend_name)
    except RelayError as e:
        # FIRST: a 403 that carries error_code "plugin_too_old" is a VERSION
        # block, not an auth failure. It must never fall through to _Revoked
        # below (that path unpairs the device for good after a few strikes).
        too_old = _as_plugin_too_old(e)
        if too_old is not None:
            raise too_old from e
        # 401/403 = this device was unpaired from the app (or its token is no
        # longer valid) → treat as revoked so the supervisor drops the pairing.
        # Each pairing owns a unique backend_id, so the old "owned by another
        # account" self-heal is gone — a fresh pairing never collides.
        if e.status in (401, 403):
            raise _Revoked() from e
        raise
    # Register succeeded → this plugin is being served again; clear any "too old"
    # banner left over from an earlier block so a recovered plugin stops showing
    # the red bar in the panel.
    STATUS.set(plugin_too_old=False, plugin_min_version="", plugin_update_url="")
    # Account email for the panel ("paired to <email>"); best-effort, may be "".
    #
    # ONLY overwritten when the response actually carries one. A pairing's
    # backend_id ↔ account binding never changes, so a response that says nothing
    # about the account (older relay, unexpected body shape) means "no news", not
    # "no account" — and clearing it would drop the panel back to the "pairing…"
    # placeholder on every reconnect, for a pairing that is perfectly healthy.
    # Still "" until the FIRST register that reports one: the email is deliberately
    # never persisted (no PII at rest), so it is unknown on every fresh start.
    account = (resp or {}).get("account", "") if isinstance(resp, dict) else ""
    if account:
        pairing.account = account
    try:
        node_count, _uploaded = await _report_object_info(relay, comfy, pairing)
        STATUS.set(state="online", node_count=node_count, error="")
        log.info("registered backend %s (%d node types)", pairing.backend_id, node_count)
    except Exception as e:  # noqa: BLE001 - online even if object_info upload failed
        STATUS.set(state="online", error=f"object_info: {e}")
        log.warning("object_info not reported (ComfyUI reachable?): %s", e)


async def _report_object_info(relay: RelayClient, comfy: ComfyClient,
                              pairing) -> tuple[int, bool]:
    """Capture this ComfyUI's object_info and ship it, unless it hasn't changed.

    Returns ``(node_count, uploaded)``. RAISES on any failure — the two callers
    (register at startup, the app-initiated refresh) want different handling, so
    neither gets a swallowed error here.

    The content-hash check is what makes a refresh cheap: object_info is
    multi-MB and the bucket is non-expiring, so a remembered hash proves the
    snapshot is still in R2 and re-uploading it would move no information at
    all. The hash is stored ONLY after a successful upload, so a failed upload
    always retries.
    """
    oi = await comfy.object_info()
    new_hash = object_info_hash(oi)
    if pairing.object_info_hash and pairing.object_info_hash == new_hash:
        log.info("object_info unchanged (hash %s), skipping upload", new_hash[:12])
        return len(oi), False
    await relay.upload_object_info(pairing.backend_id, oi)
    pairing.object_info_hash = new_hash
    STATE.save()
    log.info("uploaded object_info (hash %s)", new_hash[:12])
    return len(oi), True


# ── 随心跳上报「本机 ComfyUI 现状」──────────────────────────────────────────
#
# 中继今天对用户机器的了解只有一个 backend「在线/离线」。它因此会往一台用户自己已经
# 排了十个任务的 ComfyUI 上继续派活,也不知道哪台机器已经把某个 checkpoint 加载好了
# (换模型是几十秒级开销)。这两项就是补这个盲区的。
#
# ⭐ **本次只打通管道:插件发、中继存,中继不拿它做任何决策。** 插件更新以月计,中继
# 随时能改 —— 先把数据管道打通,将来写调度时不必再动插件、不必再等用户升级。
#
# ⛔⛔ **采集绝不在心跳的关键路径上。** 心跳每一拍读的是**上一拍采回来的**快照;采集
# 本身跑在一个独立 task 里,在两拍之间那 25s 里慢慢做完。两条理由,缺一不可:
#
#   1. 心跳不能被拖慢。中继的 onlineWindow 是 60s,心跳 25s 一拍,余量只有一拍多一点;
#      一个 hang 住的本地 HTTP 就足以让这台机器在 App 里闪成离线。
#   2. ⚠️ **ComfyUI 在它自己的主事件循环上跑推理**,一步推理的间隙里它的 HTTP 就是不
#      应答的。把采集塞进心跳,恰恰会在「队列很深」这个我们最想知道的时刻超时 ——
#      也就是这两个值最没用的那种坏法。
#
# 代价是这两个值最多**旧一拍(~25s)**。它们本来就是粗粒度的调度提示,不是实时读数。
COMFY_PROBE_HISTORY_ITEMS = 5   # 往回翻几条 /history 找「最近一次成功执行」
COMFY_PROBE_TIMEOUT = 20.0      # 一次采集的总预算(秒),必须 < 下一拍(HEARTBEAT_INTERVAL)


# ── 「哪些 prompt 是我们自己提交的」──────────────────────────────────────────
#
# ⛔ **ComfyUI 的 /queue 里认不出这个**,这一点必须先说清楚,否则下一个人会去翻
# client_id:`comfy.submit()` 每次都用 `str(uuid4())` 现造一把,插件也不留历史,所以
# 队列里那些 client_id 对我们全是陌生的。
#
# ⛔ **也不要为此把 client_id 改成固定值。** 它在 ComfyUI 侧还参与 websocket 路由等
# 我们没在用、也没验证过的行为;为了一个统计字段去动它不划算。
#
# ⭐ 不需要动它,因为我们**串行**:machine 级的 job_lock(见 _run_locked)保证任何时刻
# 整台机器上最多只有一个我们自己的 prompt 在 ComfyUI 队列里,而那个 prompt_id 就在手上。
# 于是「减掉自己」变成一次精确比对,而不是无脑减一。
#
# 是 set 而不是单个字符串:多账号配对时每个 pairing 一个 Worker,虽然共用同一把
# job_lock(所以实际上仍是 ≤1 个),但用集合表达就不必依赖那个前提。
# 是**模块级**而不是 Worker 的成员:心跳循环是 per-pairing 的,而队列是**整台机器**
# 共用的 —— 用 A 账号的心跳去看队列时,B 账号正在跑的那个 prompt 同样不是「别人的活」。
_OUR_PROMPTS: set[str] = set()


class _ComfyProbe:
    """每拍上报的 ComfyUI 现状 + 它的**离线**采集。

    上报两项:

      foreign_queue_depth  这台 ComfyUI 队列里**不是我们提交的**那些 prompt 的条数
      loaded_checkpoint    多半已经加载在显存里的那个 checkpoint(近似值,偏差见
                           jobs.last_checkpoint)

    ⭐ **为什么报「别人占了多少」而不是队列总深度**:中继自己就知道它往这台机器派了
    多少活(它自己的 jobs 表里有),总深度里我们那一部分对它信息量为零。它真正看不见
    的,是**用户自己在 ComfyUI 网页里排的那些**。

    ⚠️ **这也是个近似值。** 用户刚在网页里点下去、prompt 还没进队列的那一瞬间数不到;
    反过来,我们自己那个 prompt 处在「已提交但还没出现在 /queue」或「刚跑完已经离开」
    的窗口里时,比对不上就**不减** —— ⛔ 宁可多算一个,也不要减错:减多了会让中继以为
    这台机器很闲,那是将来调度最贵的一种错。

    用法(见 _heartbeat_loop):读 snapshot() → 发心跳 → kick() → sleep。
    kick 只是 create_task,**从不 await**;snapshot 只是读两个字段。

    ⛔ **失败一律归一成「不知道」,而且是覆盖式的**:ComfyUI 挂了/换端口了,下一拍
    就必须报 -1 和 ""。留着上一次的值不动会让中继拿一个陈旧的深度去派活,那比没有
    值更坏。
    """

    def __init__(self, comfy: Optional[ComfyClient]):
        self._comfy = comfy
        self.foreign_queue_depth: int = FOREIGN_QUEUE_UNKNOWN
        self.loaded_checkpoint: str = ""
        self.task: Optional[asyncio.Task] = None

    def snapshot(self) -> tuple[int, str]:
        """上一次采集的结果。**同步、瞬时**,给心跳循环直接用。"""
        return self.foreign_queue_depth, self.loaded_checkpoint

    def kick(self) -> None:
        """启动一次采集(已有一次在跑就什么都不做)。**同步、瞬时、不 await。**

        「在跑就跳过」既是去重也是背压:一台 ComfyUI 慢到一次采集跨了好几拍时,我们
        不会堆出一串并发请求去踩它,只是让上报多旧几拍。
        """
        if self._comfy is None:
            return                      # 没接 ComfyUI(可跑的最小配置 / 单测)
        if self.task is not None and not self.task.done():
            return
        self.task = asyncio.create_task(self._refresh())

    async def _refresh(self) -> None:
        """采一次。**永不抛异常**,任何失败都归一成「不知道」。"""
        try:
            await asyncio.wait_for(self._read_all(), COMFY_PROBE_TIMEOUT)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - 采集失败绝不能影响心跳
            self.foreign_queue_depth = FOREIGN_QUEUE_UNKNOWN
            self.loaded_checkpoint = ""
            log.debug("comfy state probe failed: %s", e)

    async def _read_all(self) -> None:
        # 两项**分别**兜底:ComfyUI 答得上队列、答不上 history(或反过来)时,
        # 能拿到的那一项照样上报。
        self.foreign_queue_depth = await self._read_foreign_queue_depth()
        self.loaded_checkpoint = await self._read_loaded_checkpoint()

    async def _read_foreign_queue_depth(self) -> int:
        """队列里**不是我们的**那些 prompt 的条数;读不到就是 FOREIGN_QUEUE_UNKNOWN。

        ⚠️ **用 /queue 而不是那个便宜得多的 `GET /prompt`**(后者只给一个
        `queue_remaining` 总数):只有 /queue 会把每个条目的 prompt_id 列出来,而
        「减掉我们自己那一个」必须是一次**精确比对**。用总数去减、靠别的信号猜我们
        在不在队列里,一旦猜错就是**减多了** —— 中继会以为这台机器很闲。

        代价说清楚:/queue 会序列化每个排队条目(prompt 图在内)。但它跑在心跳的
        **旁路**上、~25s 一次,而一个正在跑的任务本来就在以 1s 的节奏读同一个端点
        (见 QUEUE_POLL_INTERVAL),所以这条多出来的读是那个量级的 4%。
        """
        try:
            q = await self._comfy.queue()
        except Exception as e:  # noqa: BLE001
            log.debug("foreign queue depth unavailable: %s", e)
            return FOREIGN_QUEUE_UNKNOWN
        return _foreign_queue_depth(q, _OUR_PROMPTS)

    async def _read_loaded_checkpoint(self) -> str:
        try:
            hist = await self._comfy.recent_history(COMFY_PROBE_HISTORY_ITEMS)
        except Exception as e:  # noqa: BLE001
            log.debug("loaded checkpoint unavailable: %s", e)
            return ""
        return last_checkpoint(hist)


def _queue_prompt_ids(q, key: str) -> list:
    """一个 /queue 分区里每个条目的 prompt_id(下标 1),形状怪的条目原样留位。

    ⛔ **认不出 id 的条目也要计数**(用 None 占位),不能跳过:它仍然是一个占着这台
    机器的任务,只是我们认不出它是谁的。跳过 = 少算一个 = 把机器说得比实际更闲。
    """
    out = []
    for entry in (q.get(key) or []):
        if isinstance(entry, (list, tuple)) and len(entry) > 1:
            out.append(entry[1])
        else:
            out.append(None)
    return out


def _foreign_queue_depth(q, ours: set) -> int:
    """/queue 里**不是我们提交的**那些 prompt 的条数。纯函数,**绝不抛异常**。

    ``ours`` 是我们手上还在途的 prompt_id 集合(_OUR_PROMPTS)。比对不上就不减 ——
    我们那个 prompt 处在「刚提交还没进队列」或「刚跑完已经离开」的窗口里时,总数里
    本来就没有它,再减一次就减错了。
    """
    if not isinstance(q, dict):
        return FOREIGN_QUEUE_UNKNOWN
    ids = (_queue_prompt_ids(q, "queue_running")
           + _queue_prompt_ids(q, "queue_pending"))
    return sum(1 for pid in ids if pid not in ours)


# ── Making a PERSISTENT heartbeat failure visible ────────────────────────────
#
# A single failed beat stays at debug, and that is deliberate: transient network
# hiccups are the normal case, the next beat is ~25s away, and a WARNING per beat
# would drown the ComfyUI console (that is exactly why this was pushed down to
# debug in the first place). But "quiet" swallowed a CONTINUOUS failure too — the
# relay 400ing every single beat, forever, with zero symptoms anywhere. That cost
# a long production investigation on 2026-08-01: the only way to see it was to
# fire a beat by hand from the user's machine.
#
# The compromise: speak up only when the failures are CONSECUTIVE, and then shut
# up again. One WARNING at the threshold, then at most one more per
# _HEARTBEAT_WARN_EVERY failures, and one INFO when it recovers. So:
#
#   * a blip (1-2 beats)      -> nothing above debug, exactly as before;
#   * a real outage           -> one WARNING within ~75s, naming the last error;
#   * an outage lasting hours -> a line every ~50 min, not every 25 seconds.
#
# The counter is a LOCAL of the loop (one loop per pairing), so two pairings
# can't mask each other's outage and a reconnect starts from a clean slate.
_HEARTBEAT_WARN_AFTER = 3    # consecutive failures before the first WARNING (~75s)
_HEARTBEAT_WARN_EVERY = 120  # ...then one more every this many failures (~50 min)


def _note_heartbeat_failure(backend_id: str, fails: int, e: BaseException) -> int:
    """Count one failed beat; log at WARNING only when it has become persistent.

    Returns the new consecutive-failure count. Pure bookkeeping + logging: it is
    called from inside the loop's except blocks and must never raise.
    """
    fails += 1
    persistent = fails == _HEARTBEAT_WARN_AFTER or (
        fails > _HEARTBEAT_WARN_AFTER
        and (fails - _HEARTBEAT_WARN_AFTER) % _HEARTBEAT_WARN_EVERY == 0
    )
    if persistent:
        log.warning(
            "heartbeat to the relay has failed %d times in a row for backend %s "
            "(~%ds); this ComfyUI will look OFFLINE in the app and will not "
            "receive refresh requests. Last error: %s",
            fails, backend_id, fails * HEARTBEAT_INTERVAL, e,
        )
    else:
        log.debug("heartbeat error: %s", e)
    return fails


def _note_heartbeat_ok(backend_id: str, fails: int) -> int:
    """Reset the failure count; announce a recovery we had warned about."""
    if fails >= _HEARTBEAT_WARN_AFTER:
        log.info("heartbeat to the relay recovered for backend %s "
                 "(after %d consecutive failures)", backend_id, fails)
    return 0


async def _heartbeat_loop(relay: RelayClient, pairing,
                          stop: asyncio.Event | None,
                          blocked: Optional[_TooOldLatch] = None,
                          comfy: Optional[ComfyClient] = None,
                          wake: Optional[asyncio.Event] = None) -> None:
    """Keep this backend marked online. Errors are swallowed — with TWO exceptions.

    Every failure is a no-op for the loop (the claim loop owns revoke handling and
    the result path owns job errors) EXCEPT:

      * a "plugin_too_old" 403: the relay gates on register + heartbeat but NOT on
        claim, so for an always-on ComfyUI that already registered before the block
        was armed, this is the only place the block is ever observed. We arm the
        latch and stop beating; the claim loop picks it up within one poll and
        unwinds into the non-destructive handler.
      * a PERSISTENT failure: still a no-op for the loop, but it stops being
        silent — see _note_heartbeat_failure for the level/rate reasoning.

    The beat is also the plugin's only INBOUND channel while idle, so it is where
    we learn that the user asked the app to refresh something about this machine:
    the model-inventory scan (_maybe_scan_models), the object_info snapshot
    (_maybe_refresh_object_info), queued model downloads (_maybe_run_downloads)
    and queued backend tasks (_maybe_run_tasks). Each is handed to a separate
    task and this loop carries straight on — a scan can run for minutes and the
    beat must keep its ~25s rhythm throughout, or the relay's reaper would take
    us for dead.

    The beat also REPORTS this machine's ComfyUI state (how deep the user's OWN
    queue is + which checkpoint is loaded). ⛔ Those are read from _ComfyProbe's
    LAST snapshot and the refresh is kicked off AFTER the beat has been sent, so
    the two values can never delay or break a beat — see _ComfyProbe.

    ``comfy`` is optional purely so the loop can be exercised (and run) without a
    ComfyUI client; without it the object_info refresh is simply never dispatched
    and the ComfyUI state stays at its explicit "unknown".
    """
    scan: Optional[asyncio.Task] = None
    refresh: Optional[asyncio.Task] = None
    dl: Optional[asyncio.Task] = None
    bt: Optional[asyncio.Task] = None
    probe = _ComfyProbe(comfy)
    fails = 0  # CONSECUTIVE failed beats; see _note_heartbeat_failure
    try:
        while not _stopped(stop) and STATE.get_pairing(pairing.backend_id) is not None:
            # ⚠️ 读的是**上一拍**采回来的快照,一次同步的字段读取。第一拍必然是
            # 「不知道」(-1 / ""),这完全可以接受:两个值都是无条件覆盖语义,
            # 25s 后的第二拍就带上真值了。
            foreign_queue_depth, loaded_checkpoint = probe.snapshot()
            try:
                # Both receipt fields are read FRESH on every beat: a refresh that
                # finished since the last one updated them in place, so the very
                # next beat is the receipt the app is waiting for. Empty/0 until
                # we have ever captured a snapshot / served a refresh request
                # (see RelayClient.heartbeat).
                # hdrs 收响应头:中继在**没人用这个账号、且这台机器没在跑活儿**时,
                # 会在里面捎带一个建议的心跳间隔(空闲退避)。⛔ 每拍新建一个 dict,
                # 不复用 —— 一次失败的心跳留下的旧建议不该影响下一拍的节奏。
                hdrs: dict = {}
                resp = await relay.heartbeat(pairing.backend_id,
                                             pairing.object_info_hash,
                                             pairing.object_info_synced_at,
                                             foreign_queue_depth,
                                             loaded_checkpoint,
                                             headers_out=hdrs)
            except RelayError as e:
                too_old = _as_plugin_too_old(e)
                if too_old is not None:
                    if blocked is not None:
                        blocked.arm(too_old)
                    log.warning(
                        "heartbeat refused: plugin too old (min %s) — stopping the "
                        "heartbeat; this pairing will stop claiming new jobs",
                        too_old.min_version or "?",
                    )
                    return
                fails = _note_heartbeat_failure(pairing.backend_id, fails, e)
                resp = None
            except Exception as e:  # noqa: BLE001 - claim loop handles revoke
                fails = _note_heartbeat_failure(pairing.backend_id, fails, e)
                resp = None
            else:
                fails = _note_heartbeat_ok(pairing.backend_id, fails)
            # 下一拍隔多久。默认就是原来的节奏;只有**这一拍成功**且中继给了建议时
            # 才放慢。⛔ 失败路径一律用常态节奏:心跳打不通的时候更该勤快点重试,
            # 而不是顺着一个可能来自上一拍的旧建议睡过去。
            beat_after = HEARTBEAT_INTERVAL
            if resp is not None:
                # Pure dispatch: starts a task at most, never awaits the work.
                scan = _maybe_scan_models(relay, pairing, resp, scan)
                refresh = _maybe_refresh_object_info(
                    relay, comfy, pairing, resp, refresh)
                dl = _maybe_run_downloads(relay, pairing, resp, dl, comfy)
                bt = _maybe_run_tasks(relay, pairing, resp, bt, comfy)
                # ⚠️ cap 传 MAX_IDLE_BEAT,不是默认的 MAX_IDLE_SLEEP —— 后者是给
                # claim 那一觉用的紧上限,套在心跳上会把中继调深的值静默夹回去。
                beat_after = _idle_sleep_hint(hdrs, MAX_IDLE_BEAT) or HEARTBEAT_INTERVAL
            # ⭐ 采集**排在发送之后**,于是它有整整一个 sleep 周期(~25s)可以慢慢做完,
            # 而这一拍的耗时一秒都不受它影响。它同样是纯 dispatch:create_task,不 await。
            # ⛔ 位置很关键:挪到 relay.heartbeat 之前,就等于把一个可能 hang 住的本地
            # HTTP 请求塞进了心跳的关键路径。
            probe.kick()
            # ⭐ 只有**确实在退避**(节奏被放慢了)时才接受 claim 那边的叫醒。
            # ⛔ 常态节奏下也响应的话,心跳会被每一轮空闲 claim 叫起来,反而更密
            # —— claim 是无条件置位的,判断留在这一侧(只有这里知道自己睡多深)。
            waker = wake if beat_after > HEARTBEAT_INTERVAL else None
            if waker is not None:
                # 刚打完的这一拍已经把下行信号取回来了 ⇒ 之前的置位算已服务,
                # 清掉它,好让这一觉只被**之后**发生的事叫醒。
                waker.clear()
            # 可打断的 sleep:退避态下这一觉可能有几分钟,关插件时不该干等它睡完。
            await _sleep_or_stop(beat_after, stop, wake=waker)
    finally:
        # All five are this loop's children; when the pairing is torn down (unpair,
        # reconnect, shutdown) they must go with it rather than linger holding the
        # build lock and a relay client whose session is closing. (A download
        # cancelled here removes its own .part; the relay's reaper fails the row —
        # and a claimed backend task left without a result the same way.)
        for child in (scan, refresh, dl, bt, probe.task):
            await _cancel_child(child)


async def _cancel_child(task: Optional[asyncio.Task]) -> None:
    """Cancel and await a heartbeat-owned background task. Never raises."""
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception:  # noqa: BLE001 - already logged inside the task
        pass


# Heartbeat-body fields through which the app asks this machine for a refresh.
# Same semantics, same code path, one per thing that can be refreshed: the relay
# replays the timestamp of the user's last press on EVERY beat, and the plugin's
# persisted watermark turns that into exactly one piece of work.
LORAS_REQUESTED_KEY = "loras_requested_at"
OBJECT_INFO_REQUESTED_KEY = "object_info_requested_at"


def _requested_at(resp: dict, key: str = LORAS_REQUESTED_KEY) -> float:
    """A ``*_requested_at`` timestamp from a heartbeat body; 0.0 if unusable.

    BACK-COMPAT, both directions. An older relay has no such field and returns
    ``{}`` => 0.0 => nothing ever happens, which is exactly how this plugin
    behaved before the feature existed. A relay that sends something unexpected
    (null, a string, an object) also degrades to 0.0 rather than raising inside
    the heartbeat loop. Pure + separately testable.
    """
    try:
        return float(resp.get(key) or 0)
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _maybe_scan_models(relay: RelayClient, pairing, resp: dict,
                       current: Optional[asyncio.Task]) -> Optional[asyncio.Task]:
    """Start a model-inventory scan iff the app asked for a NEW one.

    ⚠️ SYNCHRONOUS AND INSTANT BY CONSTRUCTION — it is called from inside the
    heartbeat loop, so it must not await anything. All it does is compare two
    numbers and possibly hand a coroutine to the event loop; the multi-minute
    work happens in the returned task (and, inside that, in a worker thread).

    Returns the task to track (the existing one when nothing new is due), which
    the heartbeat loop keeps so it can both dedupe and tear it down.

    The watermark comparison is what makes this idempotent: the relay replays the
    same ``loras_requested_at`` on EVERY beat until the plugin reports back, so
    "greater than what we already served" is the only thing separating one user
    request from ~140 redeliveries an hour.
    """
    requested = _requested_at(resp, LORAS_REQUESTED_KEY)
    if requested <= 0:
        return current                      # old relay, or nothing pending
    if requested <= (pairing.loras_synced_at or 0):
        return current                      # already served this exact request
    if current is not None and not current.done():
        # A scan for an earlier request is still running. It is fast now (stat +
        # header reads, no digests), but a slow/network disk can still stretch
        # it across beats. Let it finish; its watermark write decides whether
        # this newer request still needs serving, and the next beat re-offers it.
        log.debug("model scan already running for backend %s", pairing.backend_id)
        return current
    log.info("app requested a model inventory refresh (backend %s)",
             pairing.backend_id)
    return asyncio.create_task(_scan_and_report(relay, pairing, requested))


async def _scan_and_report(relay: RelayClient, pairing, requested: float) -> None:
    """Scan the local model folders once and ship the manifest. Never raises.

    Failure semantics are chosen so the user can just press refresh again and so
    a broken relay cannot turn the heartbeat into a scan loop:

      * collection blew up      → warn, DON'T advance the watermark (retry next beat)
      * nothing to report       → advance (the request WAS served; a machine with
                                  no models must not rescan every 25 seconds)
      * upload failed           → warn, DON'T advance (retry next beat; a rescan
                                  is stat + headers only, so retrying is cheap)
      * uploaded / unchanged /
        relay too old (404)     → advance
    """
    bid = pairing.backend_id
    if not loras.folder_paths_available():
        # Not running inside ComfyUI (or a ComfyUI without folder_paths). This
        # cannot change later in the process, so serve the request with a shrug
        # rather than retrying it on every beat forever.
        log.debug("model scan: folder_paths unavailable, nothing to collect")
        _remember_scan(pairing, requested)
        return
    started = time.monotonic()
    try:
        manifest = await loras.collect()
    except Exception as e:  # noqa: BLE001 - a scan must never kill the heartbeat
        log.warning("model scan failed for backend %s: %s", bid, e)
        return
    n_loras = len(manifest.get("loras") or [])
    n_ckpts = len(manifest.get("checkpoints") or [])
    log.info("model scan finished in %.1fs: %d LoRA(s), %d checkpoint(s)",
             time.monotonic() - started, n_loras, n_ckpts)
    if not n_loras and not n_ckpts:
        # No models installed (or none readable). An empty upload would only
        # overwrite a previously-good manifest with nothing.
        _remember_scan(pairing, requested)
        return
    try:
        outcome = await loras.upload_for(relay, pairing, manifest)
    except Exception as e:  # noqa: BLE001 - best-effort; the app can ask again
        log.warning("model inventory upload failed for backend %s: %s", bid, e)
        return
    log.info("model inventory for backend %s: %s", bid, outcome)
    _remember_scan(pairing, requested)


# NOTE: there used to be a per-file progress callback threaded from here into
# loras.build_manifest, logged every N files. It existed for exactly one reason:
# a cold scan hashed tens of GB and stayed silent for minutes, so "still working"
# had to be made distinguishable from "wedged". Schema 3 dropped the digests
# (loras.py explains why), the scan is now stat + header reads, and the single
# "model scan finished in %.1fs" line above says everything there is to say.


def _remember_scan(pairing, requested: float) -> None:
    """Advance the served-request watermark and persist it.

    Monotonic on purpose (``max``): heartbeats to several accounts interleave and
    a stale in-flight scan must never drag the watermark backwards and cause the
    same request to be served twice.
    """
    pairing.loras_synced_at = max(pairing.loras_synced_at or 0, requested)
    STATE.save()


# ── object_info refresh (same channel, same rules, different payload) ────────
#
# WHY IT EXISTS: object_info was captured once, at register. A user who installs
# or deletes a model on the PC afterwards keeps seeing the OLD list in the app —
# so they pick a model that is gone and the generation fails. Re-capturing on the
# user's request closes that loop (the failure itself is now diagnosed too; see
# jobs.prompt_rejection).
#
# WHY IT IS CHEAP, unlike the LoRA scan: this reads ComfyUI's own node metadata
# over localhost — no walking the user's model folders, no hashing gigabytes —
# and the content hash means an unchanged ComfyUI uploads nothing at all.

def _maybe_refresh_object_info(relay: RelayClient, comfy: Optional[ComfyClient],
                               pairing, resp: dict,
                               current: Optional[asyncio.Task]) -> Optional[asyncio.Task]:
    """Start an object_info re-capture iff the app asked for a NEW one.

    ⚠️ SYNCHRONOUS AND INSTANT BY CONSTRUCTION, exactly like _maybe_scan_models:
    it runs inside the heartbeat loop, so it compares two numbers and at most
    hands a coroutine to the event loop. Returns the task to track.

    Every guard below is the same one the LoRA refresh uses, for the same
    reason: no signal (old relay, or nothing pending) => nothing happens, ever;
    a signal we already served => nothing happens; a re-capture still in flight
    => let it finish, the next beat re-offers the request.
    """
    if comfy is None:
        return current                      # no ComfyUI client wired up
    requested = _requested_at(resp, OBJECT_INFO_REQUESTED_KEY)
    if requested <= 0:
        return current                      # old relay, or nothing pending
    if requested <= (pairing.object_info_synced_at or 0):
        return current                      # already served this exact request
    if current is not None and not current.done():
        log.debug("object_info refresh already running for backend %s",
                  pairing.backend_id)
        return current
    log.info("app requested an object_info refresh (backend %s)",
             pairing.backend_id)
    return asyncio.create_task(
        _refresh_object_info(relay, comfy, pairing, requested))


async def _refresh_object_info(relay: RelayClient, comfy: ComfyClient,
                               pairing, requested: float) -> None:
    """Re-capture and report object_info once. Never raises.

    Watermark rules mirror _scan_and_report:

      * capture or upload failed → warn, DON'T advance (the next beat retries;
        the usual cause is ComfyUI momentarily unreachable, which fixes itself)
      * uploaded, or unchanged   → advance (the request WAS served — a machine
        whose node set didn't change must not re-capture every 25 seconds)
    """
    bid = pairing.backend_id
    try:
        node_count, uploaded = await _report_object_info(relay, comfy, pairing)
    except Exception as e:  # noqa: BLE001 - a refresh must never kill the heartbeat
        log.warning("object_info refresh failed for backend %s: %s", bid, e)
        return
    # Only node_count is touched: the panel's state/error belong to the
    # register + job paths and a background refresh must not overwrite them.
    STATUS.set(node_count=node_count)
    log.info("object_info refreshed for backend %s (%d node types, %s)",
             bid, node_count, "uploaded" if uploaded else "unchanged")
    pairing.object_info_synced_at = max(
        pairing.object_info_synced_at or 0, requested)
    STATE.save()
    # Beat once right now, WHETHER OR NOT anything was uploaded — the watermark
    # above just moved, and that is the receipt the app is waiting on.
    #
    # This used to be `if uploaded:`, which deadlocked the unchanged case: the
    # snapshot goes to R2 over a presigned PUT so the relay never sees it land,
    # the app therefore waits for the beat, and a machine whose node set had not
    # changed uploads nothing and so never beat — the app waited until it timed
    # out even though the refresh had completed instantly. "The refresh you asked
    # for is done" and "the content changed" are two different facts: the
    # watermark carries the first, the fingerprint carries the second, and the
    # beat must therefore go out on both paths. (Not uploading an unchanged
    # snapshot remains correct and is untouched — only the beat moved.)
    await _announce_object_info(relay, pairing)


async def _announce_object_info(relay: RelayClient, pairing) -> None:
    """Beat once, immediately, so the relay learns the refresh finished.

    Carries BOTH receipt fields: the served-request watermark
    (object_info_synced_at — "your refresh is done") and the snapshot fingerprint
    (object_info_hash — "and this is what I have"). The app waits on the former,
    so this beat must go out even when the latter did not move.

    Deliberately NOT a new endpoint or a second long-poll: the heartbeat is
    already the channel through which this plugin reports its own state, and it
    already carries both fields — so "notify" is just "beat now".

    Best-effort, and BOUNDED BY DESIGN:

      * no retry — the regular beat (≤ HEARTBEAT_INTERVAL away) carries the very
        same fingerprint, so a failure here costs latency, never correctness. A
        retry would only add load exactly when the relay is already unhappy;
      * failures are swallowed at debug level — this runs in the refresh task,
        and an escaping error would surface as an unhandled task exception;
      * it does NOT touch the heartbeat loop's own rhythm: this call is made
        from the refresh task, so the loop's sleep is neither cut short nor
        extended and its cadence is exactly what it would have been.
    """
    try:
        await relay.heartbeat(pairing.backend_id, pairing.object_info_hash,
                              pairing.object_info_synced_at)
    except Exception as e:  # noqa: BLE001 - the next regular beat carries it anyway
        log.debug("immediate beat after object_info upload failed "
                  "(the next regular beat will carry it): %s", e)


# ── model downloads (same channel, same dispatch rules, different payload) ───
#
# The heartbeat body carries `downloads_pending`: how many rows the app queued
# for this backend that nobody has claimed yet. Unlike the two refreshes above
# it is a COUNT, not a watermark — a row is consumed by claiming it, so "is
# there work" is answered by the relay each beat and there is nothing for the
# plugin to remember. The dedupe is simply "is my download task still running".
#
# ⛔ Not under job_lock: a download is network + disk and may run alongside a
# generation. One at a time per PROCESS (downloads.LOCK), shared by every
# pairing's loop, so two accounts on one machine queue rather than contend.
DOWNLOADS_PENDING_KEY = "downloads_pending"

# Set once a claim answered 404: this relay has no download endpoints. It
# cannot grow them without a redeploy, and a redeploy restarts nothing on our
# side — but asking again every beat would be pure noise, so it is per process.
_downloads_unsupported = False


def _downloads_pending(resp) -> int:
    """``downloads_pending`` from a heartbeat body; 0 for anything unusable."""
    return _pending_count(resp, DOWNLOADS_PENDING_KEY)


def _pending_count(resp, key: str) -> int:
    """A "rows waiting" count out of a heartbeat body; 0 for anything unusable.

    An older relay has no such field ⇒ 0 ⇒ nothing ever happens. Same junk
    tolerance as _requested_at: null / string / bool / negative all read as 0.
    """
    try:
        v = resp.get(key)
    except AttributeError:
        return 0
    if isinstance(v, bool):
        return 0
    try:
        n = int(v or 0)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def _maybe_run_downloads(relay: RelayClient, pairing, resp: dict,
                         current: Optional[asyncio.Task],
                         comfy: Optional[ComfyClient] = None) -> Optional[asyncio.Task]:
    """Start the download loop iff the relay says rows are waiting and none runs.

    ⚠️ SYNCHRONOUS AND INSTANT BY CONSTRUCTION, like _maybe_scan_models: it
    runs inside the heartbeat loop, reads one number and at most hands a
    coroutine to the event loop. Returns the task to track.
    """
    if _downloads_unsupported:
        return current
    if _downloads_pending(resp) <= 0:
        return current
    if current is not None and not current.done():
        return current                      # the running loop will re-claim
    log.info("relay has model downloads pending for backend %s", pairing.backend_id)
    return asyncio.create_task(_download_loop(relay, pairing, comfy))


async def _download_loop(relay: RelayClient, pairing,
                         comfy: Optional[ComfyClient] = None) -> None:
    """claim → download → claim … until the relay has nothing left (204).

    Holds downloads.LOCK around the claim as well as the transfer, so a row is
    only ever claimed by the loop that is about to work on it — a claimed row
    sitting behind another pairing's transfer would look stalled to the relay.
    Never raises: every claim failure ends the loop (the next beat with a
    positive count starts a new one), and run_download reports its own errors.
    """
    global _downloads_unsupported
    bid = pairing.backend_id
    while True:
        async with downloads.LOCK:
            try:
                job = await relay.claim_download(bid)
            except RelayError as e:
                if e.status == 404:
                    _downloads_unsupported = True
                    log.warning("relay has no model download endpoint (404) — "
                                "downloads disabled until the plugin restarts")
                else:
                    log.warning("download claim failed for backend %s: %s", bid, e)
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - next beat retries
                log.warning("download claim failed for backend %s: %s", bid, e)
                return
            if not job:
                return
            status = await downloads.run_download(relay, relay.session, job)
        if status == "done":
            await _after_download(relay, comfy, pairing)


async def _after_download(relay: RelayClient, comfy: Optional[ComfyClient],
                          pairing) -> None:
    """A new file (or a new sidecar) is on disk: re-capture /object_info and
    re-scan the inventory NOW, bypassing the watermarks (``time.time()`` as the
    request stamp), so the app sees the model without the user pressing refresh
    twice. Both callees never raise. Shared with the task loop: a successful
    ``model_sidecar_write`` must surface ``meta.origin`` the same way."""
    now = time.time()
    if comfy is not None:
        await _refresh_object_info(relay, comfy, pairing, now)
    await _scan_and_report(relay, pairing, now)


# ── backend tasks (same channel, same dispatch rules, generic payload) ───────
#
# The heartbeat body carries `tasks_pending`: how many backend-task rows the app
# queued for this backend that nobody has claimed yet. Same COUNT semantics as
# `downloads_pending` (consumed by claiming; nothing to remember here), same
# dedupe ("is my task loop still running"), same per-process 404 latch. What a
# task IS lives in tasks.py — this loop only claims, dispatches and re-scans.
#
# ⛔ Not under job_lock: a task is a bounded bit of disk I/O (hash a file, write
# a sidecar) that has nothing to do with the GPU. One at a time per PROCESS
# (tasks.LOCK), shared by every pairing's loop.
TASKS_PENDING_KEY = "tasks_pending"

# Set once a claim answered 404: this relay has no backend-task endpoints. Per
# process, for the same reason as _downloads_unsupported.
_tasks_unsupported = False


def _tasks_pending(resp) -> int:
    """``tasks_pending`` from a heartbeat body; 0 for anything unusable."""
    return _pending_count(resp, TASKS_PENDING_KEY)


def _maybe_run_tasks(relay: RelayClient, pairing, resp: dict,
                     current: Optional[asyncio.Task],
                     comfy: Optional[ComfyClient] = None) -> Optional[asyncio.Task]:
    """Start the task loop iff the relay says rows are waiting and none runs.

    ⚠️ SYNCHRONOUS AND INSTANT BY CONSTRUCTION, like _maybe_run_downloads: it
    runs inside the heartbeat loop, reads one number and at most hands a
    coroutine to the event loop. Returns the task to track.
    """
    if _tasks_unsupported:
        return current
    if _tasks_pending(resp) <= 0:
        return current
    if current is not None and not current.done():
        return current                      # the running loop will re-claim
    log.info("relay has backend tasks pending for backend %s", pairing.backend_id)
    return asyncio.create_task(_task_loop(relay, pairing, comfy))


async def _task_loop(relay: RelayClient, pairing,
                     comfy: Optional[ComfyClient] = None) -> None:
    """claim → run → claim … until the relay has nothing left (204).

    Holds tasks.LOCK around the claim as well as the work, so a row is only
    ever claimed by the loop that is about to run it. Never raises: every claim
    failure ends the loop (the next beat with a positive count starts a new
    one), and tasks.run_task reports its own outcome — success OR failure — to
    the relay and never lets a handler's exception out.
    """
    global _tasks_unsupported
    bid = pairing.backend_id
    while True:
        async with tasks.LOCK:
            try:
                row = await relay.claim_task(bid)
            except RelayError as e:
                if e.status == 404:
                    _tasks_unsupported = True
                    log.warning("relay has no backend task endpoint (404) — "
                                "backend tasks disabled until the plugin restarts")
                else:
                    log.warning("task claim failed for backend %s: %s", bid, e)
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - next beat retries
                log.warning("task claim failed for backend %s: %s", bid, e)
                return
            if not row:
                return
            done_kind = await tasks.run_task(relay, row)
        if done_kind in tasks.CHANGES_MODELS:
            await _after_download(relay, comfy, pairing)


async def _claim_loop(relay: RelayClient, worker: Worker, pairing,
                      job_lock: asyncio.Lock, stop: asyncio.Event | None,
                      blocked: Optional[_TooOldLatch] = None,
                      wake_beat: Optional[asyncio.Event] = None) -> None:
    bid = pairing.backend_id
    log.info("listening for jobs on backend %s (idle until one arrives)", bid)
    while not _stopped(stop) and STATE.get_pairing(bid) is not None:
        # Checked at the TOP of every iteration, which is deliberately the only
        # place the version block can stop us:
        #   * we do NOT interrupt an in-flight claim long-poll (~28s) — the
        #     worst case is one beat + one poll before claiming stops, which is
        #     fine for a policy change and keeps the poll path simple;
        #   * we do NOT abort a job that is already generating — _run_locked
        #     completes at the bottom of the loop body, so a running job finishes
        #     and reports its result normally. Only NEW work is stopped.
        if blocked is not None:
            blocked.check()  # raises _PluginTooOld → _serve_pairing's handler
        try:
            # 两个 event 各管一个方向:stop 让 claim 自己那一觉能被叫醒(退避时它会
            # 睡一会儿);wake_beat 是反方向 —— 中继不再建议退避时由 claim 置位,
            # 把可能正睡到几分钟一拍的心跳叫起来(它是下行信号的唯一通道)。
            job = await relay.claim(bid, stop=stop, wake_beat=wake_beat)
        except RelayError as e:
            # Same discrimination as _register: a "plugin_too_old" 403 is a
            # version block, NOT an auth rejection, so it must never become a
            # revoke strike. It propagates to _serve_pairing's non-destructive
            # handler, which stops this claim loop for the backoff window.
            too_old = _as_plugin_too_old(e)
            if too_old is not None:
                raise too_old from e
            if e.status in (401, 403):
                raise _Revoked() from e
            log.warning("claim error: %s; retrying in 3s", e)
            await asyncio.sleep(3)
            continue
        except Exception as e:  # noqa: BLE001
            log.warning("claim error: %s; retrying in 3s", e)
            await asyncio.sleep(3)
            continue
        if job:
            log.info("claimed job %s", job.get("id"))
            # Serialize on the single GPU; STATUS.active is set inside _run_locked
            # only while the job is actually on the GPU (not while it queues).
            await _run_locked(job_lock, worker, job)


def _stopped(stop: asyncio.Event | None) -> bool:
    return stop is not None and stop.is_set()
