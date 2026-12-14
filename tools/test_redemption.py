#!/usr/bin/env python3
"""Exercise the redemption API on a fresh loopback server. Only --qr needs extra packages.

    python tools/test_redemption.py
    python tools/test_redemption.py --load
    python tools/test_redemption.py --qr  # optional: pip install qrcode pillow zxing-cpp
"""
import csv
import datetime as dt
import importlib.util
import json
import math
import re
import sys
import threading
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = {"member_ref": "m_1234abcd", "member_id": "private-id", "name": "Example Guest",
           "email": "private@example.org", "phone": "512-555-0118", "token": "hidden-marker"}
STAFF = {"code", "status", "reward_title", "reward_description", "expires_at", "used_at"}


def rows(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@contextmanager
def server():
    # Loading a fresh module resets both core state and the extension closures.
    spec = importlib.util.spec_from_file_location("mock_api", ROOT / "mock-api/server.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    with api.MockServer(("127.0.0.1", 0), api.Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield api, httpd.server_port
        finally:
            httpd.shutdown()
            thread.join()


def request(port, path, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        data = json.dumps(body) if body is not None else None
        conn.request("POST" if data is not None else "GET", path, data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.load(response)
    finally:
        conn.close()


def counter(red, code=None):
    return f"/staff/places/{red['place_id']}/codes/" + quote(code or red["code"], safe="")


class RedemptionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.api, self.port = stack.enter_context(server())
        self.reward = next(r for r in self.api.REWARDS if r["is_active"])

    def call(self, path, body=None, expected=200):
        status, result = request(self.port, path, body)
        self.assertEqual(status, expected, path)
        text = json.dumps(result)
        for marker in PRIVATE.values():
            self.assertNotIn(marker, text)
        self.assertNotRegex(text, r'"(?:member_ref|member_id|user_id|email|phone|display_name|redemption_id)"\s*:'
                                  r'|\bm_[0-9a-f]{8}\b|@|Traceback')
        if status >= 400:
            self.assertIn("error", result)
        if path.startswith("/staff/") and "code" in result:
            self.assertEqual(set(result), STAFF | ({"error"} if status >= 400 else set()))
        return result

    def issue(self):
        return self.call("/redemptions", {**PRIVATE, "reward_id": self.reward["id"], "check_in": True}, 201)

    def test_counter(self):
        red = self.issue()
        self.assertRegex(red["code"], r"^QW-[2-9A-HJ-NP-Z]{4}$")
        self.assertTrue(red["check_in"])
        self.assertEqual(red["rewards"]["title"], self.reward["title"])
        other = next(p for p in self.api.PLACE_BY_ID if p != red["place_id"])
        for path in (counter({**red, "place_id": other}), counter(red, "QW-0000")):
            self.assertEqual(self.call(path, expected=404), {"error": "unknown_code"})
            self.assertEqual(self.call(path + "/redeem", {}, 404), {"error": "unknown_code"})
        path = counter(red)
        view = self.call(path)
        self.assertEqual(view, dict(code=red["code"], status="active", expires_at=red["expires_at"], used_at=None,
                                    reward_title=self.reward["title"], reward_description=self.reward["description"]))
        done = self.call(path + "/redeem", PRIVATE)
        self.assertTrue(done["used_at"])
        self.assertEqual(done, {**view, "status": "used", "used_at": done["used_at"]})
        self.assertEqual(self.call(path), done)
        self.assertEqual(self.call(path + "/redeem", {}, 409), dict(done, error="already_used"))
        self.assertEqual(self.call(f"/redemptions/{red['id']}/cancel", {}, 409), {"error": "already_used"})

    def test_cancel(self):
        red = self.issue()
        cancel = f"/redemptions/{red['id']}/cancel"
        self.assertEqual(self.call(cancel, PRIVATE)["status"], "cancelled")
        self.assertEqual(self.call(cancel, {}, 409), {"error": "already_cancelled"})
        self.assertEqual(self.call("/redemptions/deadbeef/cancel", {}, 404), {"error": "not_found"})
        view = self.call(counter(red))
        self.assertEqual(view["status"], "cancelled")
        self.assertIsNone(view["used_at"])
        self.assertEqual(self.call(counter(red) + "/redeem", {}, 409), dict(view, error="already_cancelled"))
        inactive = next(r for r in self.api.REWARDS if not r["is_active"])
        self.call("/redemptions", {"reward_id": inactive["id"]}, 400)

    def test_clock_boundary(self):
        start = self.api.now()
        with patch.object(self.api, "now", return_value=start) as clock:
            red = self.issue()
            end = start + dt.timedelta(seconds=900)
            self.assertEqual(red["created_at"], start.isoformat())
            self.assertEqual(red["expires_at"], end.isoformat())
            self.call("/clock/advance", {"days": 7})
            self.assertEqual(self.call(counter(red))["status"], "active")
            clock.return_value = end - dt.timedelta(seconds=1)
            self.assertEqual(self.call(counter(red))["status"], "active")
            clock.return_value = end
            view = self.call(counter(red))
            self.assertEqual(view["status"], "expired")
            clock.return_value += dt.timedelta(seconds=1)
            self.assertEqual(self.call(counter(red) + "/redeem", {}, 409), dict(view, error="already_expired"))
            self.assertEqual(self.call(f"/redemptions/{red['id']}/cancel", {}, 409), {"error": "already_expired"})

    def test_errors(self):
        self.assertEqual(self.call("/redemptions", {"reward_id": PRIVATE["email"]}, 400),
                         {"error": "unknown_or_inactive_reward"})
        self.assertEqual(self.call(counter(self.issue(), PRIVATE["email"]), expected=404), {"error": "unknown_code"})

    def test_code_spelling(self):
        with patch.object(self.api, "new_code", return_value="QW-7FSK"):
            red = self.issue()
        for code in ("qw 7fsk", "QW7FSK", " Qw-7fSk "):
            self.assertEqual(self.call(counter(red, code))["code"], red["code"])
        for bad in ("XX-7FSK", "QW-7FSKx", "QW-7F\u017fK", "QW-7F\u00a0SK", "QW-7F\tSK", "QW-7F\nSK",
                    "QW-7FS\u212a", "\uff31W-7FSK", "QW-7FSK;extra", "QW-7FSK\x00", "../private", "QW-7FSK\n"):
            with self.subTest(code=bad):
                self.call(counter(red, bad), expected=404)
                self.call(counter(red, bad) + "/redeem", {}, 404)
        self.assertEqual(self.call(counter(red, "qw 7fsk") + "/redeem", {})["status"], "used")

    def test_code_path(self):
        red = self.issue()
        path = counter(red)
        for suffix in ("%2F", ";extra", "%2f..%2fprivate", "/../private", "%252F", "%ff", "%", "%5C"):
            with self.subTest(suffix=suffix):
                self.call(path + suffix, expected=404)
                self.call(path + suffix + "/redeem", {}, 404)
        self.call(path + "%2Fredeem", {}, 404)
        self.call(path + "/redeem;extra", {}, 404)
        self.assertEqual(self.call(path)["status"], "active")

    def test_check_in(self):
        payload = {"reward_id": self.reward["id"]}
        for body in (payload, dict(payload, check_in=False)):
            self.assertIs(self.call("/redemptions", body, 201)["check_in"], False)
        for bad in ("false", 1, None, PRIVATE):
            with self.subTest(value=bad):
                self.call("/redemptions", dict(payload, check_in=bad), 400)
        self.assertEqual(len(self.api.REDEMPTIONS), 2)


    def test_reward_type(self):
        for bad in ([], {}, None, "missing"):
            with self.subTest(reward=bad):
                self.assertEqual(self.call("/redemptions", {"reward_id": bad}, 400),
                                 {"error": "unknown_or_inactive_reward"})

    def race(self, path, body):
        gate = threading.Barrier(70, timeout=15)

        def worker():
            gate.wait()
            return request(self.port, path, body)

        with ThreadPoolExecutor(70) as pool:
            tasks = [pool.submit(worker) for _ in range(70)]
            return [t.result() for t in tasks]

    def test_races(self):
        route = counter(self.issue()) + "/redeem"
        results = self.race(route, {})
        self.assertEqual(Counter((s, r.get("error")) for s, r in results), {(200, None): 1, (409, "already_used"): 69})
        self.assertEqual(len({r["used_at"] for _, r in results}), 1)


def qr_round_trip():
    """Model a team's verify link with the staff GET URL. No verification page ships in the pack."""
    import qrcode
    import zxingcpp
    from urllib.parse import urlsplit

    with server() as (api, port):
        reward = next(r for r in api.REWARDS if r["is_active"])
        origin = f"http://127.0.0.1:{port}"

        def scan(red, spelling):
            url = origin + counter(red, spelling)
            image = qrcode.make(url).get_image()
            decoded = zxingcpp.read_barcode(image)
            if decoded is None or decoded.text != url:
                raise AssertionError("QR did not round-trip")
            return urlsplit(decoded.text).path

        def check(path, body, status, state):
            actual, result = request(port, path, body)
            if actual != status or (result.get("error") or result.get("status")) != state:
                raise AssertionError(f"unexpected QR response: HTTP {actual}, expected {status} {state}")

        def issue():
            status, red = request(port, "/redemptions", {"reward_id": reward["id"]})
            if status != 201:
                raise AssertionError("could not issue QR reward")
            return red

        with patch.object(api, "new_code", return_value="QW-7F3K"):
            example = issue()
        for spelling in ("QW-7F3K", "qw 7f3k", "QW7F3K", " Qw-7F3k "):
            check(scan(example, spelling), None, 200, "active")
        for spelling in ("XX-7F3K", "QW-7F3Kx", "QW-7F3\u212a", "qw\u00a07f3k"):
            path = scan(example, spelling)
            check(path, None, 404, "unknown_code")
            check(path + "/redeem", {}, 404, "unknown_code")
        for red in (example, issue()):
            path = scan(red, red["code"].lower().replace("-", " "))
            check(path, None, 200, "active")
            check(path + "/redeem", {}, 200, "used")
            check(path, None, 200, "used")
            check(path + "/redeem", {}, 409, "already_used")
    print("QR encode, decode, verify, redeem and repeat checks passed.")


def rush_hour():
    """Compress one synthetic year into back-to-back counter visits on one mock."""
    events = sorted(rows("privacy/redemptions.csv"), key=lambda row: row["created_at"])
    workers = 70
    durations = []
    failures = Counter()
    issued = set()
    lock = threading.Lock()

    def hit(step, path, body=None, expected=200):
        start = time.perf_counter()
        try:
            status, result = request(port, path, body)
        finally:
            with lock:
                durations.append((time.perf_counter() - start) * 1000)
        if status != expected:
            raise ValueError(f"{step} HTTP {status}")
        return result

    def visit(row):
        try:
            # Never transmit the historical member reference, code or redemption ID.
            red = hit("issue", "/redemptions", {"reward_id": row["reward_id"], "check_in": row["check_in"] == "True"}, 201)
            with lock:
                if red["code"] in issued:
                    raise ValueError("duplicate issue")
                issued.add(red["code"])
            if red["place_id"] != row["place_id"]:
                raise ValueError("wrong place")
            if row["status"] == "cancelled":
                return hit("cancel", f"/redemptions/{red['id']}/cancel", {})["status"]
            if row["status"] == "expired":
                return "no-show"  # leave it outstanding during the rush
            if hit("verify", counter(red))["status"] != "active":
                raise ValueError("unexpected verify state")
            return hit("redeem", counter(red) + "/redeem", {})["status"]
        except (OSError, HTTPException, ValueError, KeyError) as exc:
            with lock:
                failures[str(exc) if type(exc) is ValueError else type(exc).__name__] += 1
            return "failed"

    with server() as (api, port):
        start = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            results = Counter(pool.map(visit, events))
        seconds = time.perf_counter() - start
        # Age the no-shows only after timing, without changing the computer clock.
        with patch.object(api, "now", return_value=api.now() + dt.timedelta(minutes=15)):
            api.expire_old()
        states = Counter(r["status"] for r in api.REDEMPTIONS.values())
    durations.sort()
    print(f"{workers} workers, {len(events)} visits, {len(durations)} requests in {seconds:.2f}s "
          f"({len(durations) / seconds:.1f} requests/s)")
    print("Request latency (ms):", " ".join(f"p{p}={durations[math.ceil(p * len(durations) / 100) - 1]:.2f}"
                                           for p in (50, 90, 95, 99, 100)))
    print("Visits:", dict(results), "Final states:", dict(states), "Errors:", dict(failures))
    expected = Counter(r["status"] for r in events)
    visits = expected.copy()
    visits["no-show"] = visits.pop("expired")
    if failures or states != expected or results != visits:
        sys.exit("Rush-hour replay failed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--load"]:
        rush_hour()
    elif sys.argv[1:] == ["--qr"]:
        qr_round_trip()
    else:
        unittest.main(verbosity=2)
