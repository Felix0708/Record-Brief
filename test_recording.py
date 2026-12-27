"""Run with ./venv/bin/python3 test_recording.py (no microphone or AI calls)."""
import tempfile
import subprocess
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

import audio_capture
import menu_app as app
import speech


def fake_app(directory):
    return SimpleNamespace(
        is_recording=False, recorded_frames=[], audio_stream=None, online_capture=None,
        recording_session_dir=directory, record_start_time=None, active_background_jobs=0,
        sample_rate=16000, meeting_mode="mixed", selected_device_index=None,
        selected_device_name="Default microphone", selected_engine="agy", selected_model="test",
        reasoning_effort="low", whisper_size="small", language="ko", summary_style="standard",
        status_item=SimpleNamespace(title=""), toggle_record_item=SimpleNamespace(title=""),
        set_menubar_title=Mock(), update_timer_loop=Mock(), process_recording_pipeline=Mock(),
        auto_copy_clipboard=False, menu_history=Mock(), build_recent_history_items=Mock(return_value=[]),
        on_open_history_item=Mock(),
    )


def main():
    with tempfile.TemporaryDirectory() as temporary, \
         patch.object(app.rumps, "alert") as alert, \
         patch.object(app.rumps, "notification"), \
         patch.object(app.rumps, "quit_application") as quit_app, \
         patch.object(app.threading, "Thread") as thread:
        directory = Path(temporary)
        instance = fake_app(directory)

        # Menu exit preserves live recording, pending writes, and unsaved retry buffers.
        for recording, jobs, frames in [(True, 0, []), (False, 1, []), (False, 0, [np.zeros((1, 1))])]:
            instance.is_recording, instance.active_background_jobs, instance.recorded_frames = recording, jobs, frames
            app.RecordBriefApp.quit_application(instance, None)
            quit_app.assert_not_called()
        instance.is_recording, instance.active_background_jobs, instance.recorded_frames = False, 0, []
        app.RecordBriefApp.quit_application(instance, None)
        quit_app.assert_called_once()

        # Online mode actually uses native system+mic capture, never silent mic-only fallback.
        with patch.object(app, "OUTPUTS_DIR", directory), \
             patch.object(app, "OnlineAudioCapture") as online, \
             patch.object(app.sd, "InputStream") as mic:
            app.RecordBriefApp.start_recording(instance)
            online.return_value.start.assert_called_once()
            mic.assert_not_called()
            app.RecordBriefApp.stop_recording(instance)
            online.return_value.stop.assert_called_once()
            assert thread.call_args.kwargs["args"][0] is True

            instance.active_background_jobs = 0
            existing_dirs = set(directory.iterdir())
            online.return_value.start.side_effect = RuntimeError("permission denied")
            app.RecordBriefApp.start_recording(instance)
            assert not instance.is_recording and instance.online_capture is None
            assert set(directory.iterdir()) == existing_dirs  # Failed start leaves no empty folder.
            mic.assert_not_called()

            instance.meeting_mode = "mic"
            app.RecordBriefApp.start_recording(instance)
            mic.return_value.start.assert_called_once()
            callback = mic.call_args.kwargs["callback"]
            callback(np.full((1600, 1), 0.25, dtype=np.float32), 1600, None, None)
            assert len(instance.recorded_frames) == 1
            # Disk full must retain the buffer, block exit, and allow a successful retry.
            with patch.object(app.sf, "write", side_effect=OSError("disk full")):
                app.RecordBriefApp.stop_recording(instance)
            assert len(instance.recorded_frames) == 1
            previous_quits = quit_app.call_count
            app.RecordBriefApp.quit_application(instance, None)
            assert quit_app.call_count == previous_quits
            app.RecordBriefApp.stop_recording(instance)
            assert not instance.recorded_frames
            assert sf.info(instance.recording_session_dir / "recording.wav").frames == 1600
            assert thread.call_args.kwargs["args"][0] is False

        # Different source rates/channels, unequal durations, and clipping protection.
        mic = np.zeros((48000, 2), dtype=np.float32)
        mic[12000:24000] = 0.8
        system = np.zeros(32000, dtype=np.float32)
        system[4000:8000] = 0.8
        sf.write(directory / "microphone.wav", mic, 48000)
        sf.write(directory / "system.wav", system, 16000)
        result = audio_capture.mix_online_audio(directory)
        mixed, rate = sf.read(result)
        assert rate == 16000 and len(mixed) == 32000
        assert np.max(np.abs(mixed)) <= 1
        assert abs(mixed[2000]) < 0.01 and mixed[6000] > 0.8 and abs(mixed[10000]) < 0.01
        assert (directory / "microphone.wav").exists() and (directory / "system.wav").exists()
        (directory / "system.wav").unlink()
        audio_capture.mix_online_audio(directory)  # no system playback is a valid silent source
        (directory / "microphone.wav").unlink()
        try:
            audio_capture.mix_online_audio(directory)
            raise AssertionError("Missing microphone must fail")
        except RuntimeError:
            pass

        # Estimated labels cannot become the summary's evidence, even when the model invents a name.
        instance = fake_app(directory)
        with patch.object(app, "transcribe_audio", return_value="[00:00] ORIGINAL_UTTERANCE"), \
             patch.object(app, "run_ai_cli", side_effect=["INVENTED_SPEAKER", "# Notes"]) as ai, \
             patch.object(app.subprocess, "run"):
            app.RecordBriefApp.execute_transcription_and_notes(
                instance, directory / "recording.wav", directory, "test date", "test-session",
            )
        prompt = ai.call_args_list[1].args[1]
        assert "ORIGINAL_UTTERANCE" in prompt and "INVENTED_SPEAKER" not in prompt
        estimate = (directory / "녹취록_화자추정.md").read_text()
        assert estimate.startswith("> **주의: 문맥 기반 추정**")
        assert not (directory / "녹취록_화자분리.md").exists()
        assert "미확인" in app.build_meeting_notes_prompt("test", "today")
        assert "원문 문장을 그대로 보존" in app.build_diarization_prompt("test", "today")
        assert alert.called

        # CLI failures expose category/exit code, never the command or transcript.
        secret = "SYNTHETIC_PRIVATE_TRANSCRIPT"
        for engine in ["agy", "codex", "claude"]:
            with patch.object(app.shutil, "which", return_value="/synthetic/cli"), \
                 patch.object(app.subprocess, "run", side_effect=subprocess.TimeoutExpired(["cli", secret], 240)):
                try:
                    app.run_ai_cli(engine, secret)
                    raise AssertionError("Timeout must fail")
                except app.AIRequestError as error:
                    assert error.code == "timeout" and secret not in str(error)
            with patch.object(app.shutil, "which", return_value="/synthetic/cli"), \
                 patch.object(app.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=" \n", stderr=secret)):
                try:
                    app.run_ai_cli(engine, secret)
                    raise AssertionError("Empty response must fail")
                except app.AIRequestError as error:
                    assert error.code == "empty_response" and secret not in str(error)
        with patch.object(app.shutil, "which", return_value="/synthetic/cli"), \
             patch.object(app.subprocess, "run", side_effect=[
                 SimpleNamespace(returncode=1, stdout="", stderr="--effort is not supported"),
                 SimpleNamespace(returncode=0, stdout=json.dumps({"event":"result","result":{"status":"SUCCESS","response":"RECOVERED"}}), stderr=""),
             ]) as cli:
            assert app.run_ai_cli("agy", "test", "test-model") == "RECOVERED"
            assert "--effort" not in cli.call_args.args[0]

        # Both attempts fail: notes still saved, but report partial completion and persist a safe cause.
        failed_session = directory / "failed-session"
        failed_session.mkdir()
        with patch.object(app, "transcribe_audio", return_value=secret), \
             patch.object(app, "run_ai_cli", side_effect=[
                 app.AIRequestError("agy", "empty_response"),
                 app.AIRequestError("agy", "empty_response"), "# SAVED_NOTES",
             ]) as ai, patch.object(app.time, "sleep"), \
             patch.object(app.rumps, "notification") as notify, patch.object(app.subprocess, "run"):
            app.RecordBriefApp.execute_transcription_and_notes(
                instance, failed_session / "recording.wav", failed_session, "test date", "failed-session",
            )
        assert ai.call_count == 3
        assert "부분 완료" in notify.call_args.args[1]
        assert not (failed_session / "녹취록_화자추정.md").exists()
        status = json.loads((failed_session / "speaker_status.json").read_text())
        assert status["status"] == "failed" and status["attempts"] == 2
        assert status["error_code"] == "empty_response" and secret not in json.dumps(status)
        assert json.loads((failed_session / "meta.json").read_text())["speaker_labels"] == "missing"

        # Recover from the saved transcript without STT or replacing either existing document.
        before = {name: (failed_session / name).read_bytes() for name in ["녹취록.md", "회의록.md"]}
        with patch.object(app, "OUTPUTS_DIR", directory), \
             patch.object(app, "run_ai_cli", return_value="RECOVERED_SPEAKERS") as ai, \
             patch.object(app, "transcribe_audio") as stt:
            recovered = app.retry_speaker_notes(failed_session, "agy", "test", "low")
            assert recovered["status"] == "complete"
            stt.assert_not_called()
            ai.assert_called_once()
            try:
                app.retry_speaker_notes(failed_session, "agy", "test", "low")
                raise AssertionError("Must not overwrite an existing document")
            except ValueError:
                pass
        assert before == {name: (failed_session / name).read_bytes() for name in before}
        assert json.loads((failed_session / "meta.json").read_text())["speaker_status"]["status"] == "complete"

        for code, attempts in [("authentication", 1), ("timeout", 2)]:
            with patch.object(app, "run_ai_cli", side_effect=app.AIRequestError("agy", code)) as ai, patch.object(app.time, "sleep"):
                status, _, _ = app.generate_speaker_notes(directory, "test", "date", "agy", "test", "low")
                assert ai.call_count == attempts and status["status"] == "failed"
        with patch.object(app, "run_ai_cli", side_effect=[app.AIRequestError("codex", "quota_exceeded"), "FALLBACK_RESULT"]) as ai:
            status, engine, _ = app.generate_speaker_notes(directory, "test", "date", "codex", "test", "low")
            assert status["status"] == "failed" and engine == "codex"
            assert ai.call_count == 1  # Never share with a second provider automatically.

        for engine in app.AI_NAMES:
            response = "OK"
            if engine == "agy":
                response = json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "OK"}})
            with patch.object(app.shutil, "which", return_value="/synthetic/cli"), \
                 patch.object(app.subprocess, "run", return_value=SimpleNamespace(stdout=response, stderr="", returncode=0)) as cli:
                assert app.run_ai_cli(engine, secret) == "OK"
                assert secret not in str(cli.call_args.args[0])
                assert secret in cli.call_args.kwargs["input"]

        # Simulate switching languages and speakers in the same block. Avoid external inference.
        src = directory / "source.wav"
        sf.write(src, np.ones(16000*4)*.1, 16000)
        acoustic = [(0, 2, 0), (2, 4, 1)]
        result = ("안녕, hello 日本語", [("안녕", 0, 1), ("hello", 1, 2), ("日本語", 2, 4)])
        with patch.object(speech, "acoustic_turns", return_value=acoustic), \
             patch.object(speech, "recognize", return_value=result) as recognize:
            for language in speech.LANGUAGES:
                report = {}
                recognize.return_value = ({"ko":"안녕","ja":"はい","en":"hello"}.get(language.split("-")[0]), [])
                app.transcribe_audio(src, "cohere", language, report)
                assert recognize.call_args.args[2] == (None if "-" in language else language)
                assert report["processed"] == report["samples"] == 64000
            recognize.return_value = result
            for engine in ("local", "claude"):
                folder = directory / engine
                folder.mkdir()
                with patch.object(app, "run_ai_cli", side_effect=app.AIRequestError(engine, "authentication")) as ai, \
                     patch.object(app.subprocess, "run"):
                    app.RecordBriefApp.execute_transcription_and_notes(
                        instance, src, folder, "today", "test", engine=engine, language="ko-ja-en")
                    assert ai.call_count == int(engine != "local")
                meta = json.loads((folder / "meta.json").read_text())
                assert meta["speaker_labels"] == "audio_diarization"
                assert meta["notes_status"]["status"] == ("skipped" if engine == "local" else "failed")
                assert not (folder / "회의록.md").exists()
                separated = (folder / "녹취록_화자분리.md").read_text()
                assert "화자 1**: 안녕, hello" in separated and "화자 2**: 日本語" in separated
                with patch.object(app, "OUTPUTS_DIR", directory), patch.object(app, "run_ai_cli", return_value="NOTES"):
                    app.retry_speaker_notes(folder, "codex", "test", "low", notes=True)
                    assert (folder / "회의록.md").read_text() == "NOTES"
                    assert (folder / "녹취록_화자분리.md").read_text() == separated
            recognize.side_effect = [ValueError("unavailable"), result]
            report = {}
            app.transcribe_audio(src, "cohere", "ko-ja-en", report)
            assert report["engines"] == ["large-v3-turbo"] and report["fallback_count"] == 1
            recognize.side_effect = [("", []), result]
            report = {}
            assert "hello" in app.transcribe_audio(src, "nano", "ko-ja-en", report)
            assert len(report["review"]) == 1
        # A prior session has whole-line timestamps only. Preserve every timestamp and character.
        old = directory / "old"
        old.mkdir()
        sf.write(old / "recording.wav", np.ones(64000)*.1, 16000)
        original = "# Test\n\n---\n\n[00:00] First.\n[00:00:02] 二 번째\n"
        (old / "녹취록.md").write_text(original)
        with patch.object(app, "OUTPUTS_DIR", directory), patch.object(speech, "acoustic_turns", return_value=acoustic), \
             patch.object(app, "run_ai_cli") as ai:
            status = app.recover_speakers(old)
            assert status["labeled"] == status["total"] == 2
            assert (old / "녹취록.md").read_text() == original
            assert "[00:00:02] **화자 2**: 二 번째" in (old / "녹취록_화자분리.md").read_text()
            ai.assert_not_called()
            try:
                app.recover_speakers(old)
                raise AssertionError("Existing speaker file must be preserved")
            except ValueError:
                pass
        for n in (1, 16000, 16000*63+3):
            spans = list(speech.ranges(np.ones(n, dtype=np.float32), True))
            assert spans[0][0] == 0 and spans[-1][-1] == n
            assert all(b == c for (_, b), (c, _) in zip(spans, spans[1:]))
            assert all(0 < b-a <= 14*16000 for a,b in spans)

        # Third-party script detection, 1h+ timestamps, settings persistence, meta snapshot, history filter.
        assert speech.script("Привет мир") == "other" and speech.script("123...!?") is None
        assert speech.script("안녕") == "ko" and speech.script("日本語") == "ja"
        assert speech.timestamp(65) == "01:05" and speech.timestamp(3665) == "01:01:05"
        settings_path = directory / "settings.json"
        app.save_settings({"selected_engine": "claude", "language": "ko-en", "auto_copy_clipboard": False,
                           "selected_engine_bad": 123, "reasoning_effort": "invalid"}, settings_path)
        loaded = app.load_settings(settings_path)
        assert loaded == {"selected_engine": "claude", "language": "ko-en", "auto_copy_clipboard": False}
        settings_path.write_text("{broken", encoding="utf-8")
        assert app.load_settings(settings_path) == {}
        snap_dir = directory / "snap"
        snap_dir.mkdir()
        instance.meeting_mode, instance.selected_device_name = "mic", "Changed Mic"
        with patch.object(app, "transcribe_audio", return_value="[00:00] ok"), \
             patch.object(app.subprocess, "run"):
            app.RecordBriefApp.execute_transcription_and_notes(
                instance, src, snap_dir, "today", "snap", engine="local",
                meeting_mode="file", audio_device="",
            )
        snap_meta = json.loads((snap_dir / "meta.json").read_text())
        assert snap_meta["meeting_mode"] == "file" and snap_meta["audio_device"] == ""
        hist_dir = directory / "hist"
        (hist_dir / "2026-01-02_ok").mkdir(parents=True)
        (hist_dir / "2026-01-02_ok" / "녹취록.md").write_text("ok", encoding="utf-8")
        (hist_dir / "2026-01-03_empty").mkdir()
        with patch.object(app, "OUTPUTS_DIR", hist_dir):
            history_names = [it.folder_path.name for it in app.RecordBriefApp.build_recent_history_items(instance)
                             if hasattr(it, "folder_path")]
        assert history_names == ["2026-01-02_ok"]
    root = Path(__file__).resolve().parent
    (root / "work").mkdir(exist_ok=True)
    native_test = root / "work" / "test-capture"
    subprocess.run([
        "xcrun", "swiftc", "-parse-as-library", "-D", "CAPTURE_SELF_TEST",
        str(root / "capture_audio.swift"), str(root / "test_capture.swift"),
        "-module-cache-path", str(root / "work" / "swift-cache"), "-o", str(native_test),
    ], check=True)
    with tempfile.TemporaryDirectory() as temporary:
        subprocess.run([str(native_test), temporary], check=True)
        mixed, rate = sf.read(audio_capture.mix_online_audio(Path(temporary)))
        assert rate == 16000 and abs(len(mixed) / rate - 0.6) < 0.001
        assert abs(mixed[int(rate * 0.3)] - 0.5) < 0.002
        assert abs(mixed[int(rate * 0.4)]) < 0.002
    binary = audio_capture.capture_binary()
    subprocess.run(["/usr/bin/codesign", "--verify", str(binary)], check=True)
    print("PASS: recording, native audio, exit protection, CLI errors, speaker retries/recovery, partial completion, production build")


if __name__ == "__main__":
    main()
