"""Exercise the sync tool using only disposable local Git repositories."""
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "tools/sync-dev-lws.sh"


class SyncTest(unittest.TestCase):
    def run_cmd(self, *args, check=True):
        return subprocess.run(args, cwd=self.root, capture_output=True,
                              text=True, check=check)

    def git(self, *args):
        return self.run_cmd("git", *args).stdout.strip()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-b", "dev-lws")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.org")
        self.git("commit", "--allow-empty", "-m", "base")
        for remote in ("research", "rj"):
            self.git("init", "--bare", f".git/{remote}.git")
            self.git("remote", "add", remote, f".git/{remote}.git")
            self.git("push", remote, "HEAD:dev-lws")

    def test_resume_and_repeat(self):
        self.git("commit", "--allow-empty", "-m", "update")
        self.git("push", "research", "HEAD:dev-lws")
        self.assertEqual(self.run_cmd(SCRIPT, check=False).returncode, 1)
        self.run_cmd(SCRIPT, "--sync")
        self.run_cmd(SCRIPT, "--sync")
        self.run_cmd(SCRIPT)

    def test_refuse_divergence(self):
        self.git("commit", "--allow-empty", "-m", "mirror only")
        self.git("push", "rj", "HEAD:dev-lws")
        self.git("switch", "-c", "other", "HEAD~1")
        self.git("commit", "--allow-empty", "-m", "research only")
        self.git("push", "research", "HEAD:dev-lws")
        before = self.git("ls-remote", "rj")
        self.assertNotEqual(self.run_cmd(SCRIPT, "--sync", check=False).returncode, 0)
        self.assertEqual(self.git("ls-remote", "rj"), before)

    def test_stale_local_and_multiple_push_urls(self):
        self.git("commit", "--allow-empty", "-m", "new upstream")
        self.git("push", "research", "HEAD:dev-lws")
        self.git("switch", "-c", "local", "HEAD~1")
        self.git("branch", "-m", "dev-lws", "upstream")
        self.git("branch", "-m", "dev-lws")
        before = self.git("ls-remote", "rj")
        self.assertNotEqual(self.run_cmd(SCRIPT, "--publish", check=False).returncode, 0)
        self.git("remote", "set-url", "--add", "--push", "rj", ".git/rj.git")
        self.git("remote", "set-url", "--add", "--push", "rj", ".git/research.git")
        self.assertNotEqual(self.run_cmd(SCRIPT, "--sync", check=False).returncode, 0)
        self.assertEqual(self.git("ls-remote", "rj"), before)

    def test_publish(self):
        self.git("commit", "--allow-empty", "-m", "integrated")
        self.run_cmd(SCRIPT, "--publish")
        for remote in ("research", "rj"):
            self.assertEqual(self.git("ls-remote", remote, "refs/heads/dev-lws").split()[0],
                             self.git("rev-parse", "HEAD"))
        (self.root / "pending").touch()
        self.assertNotEqual(self.run_cmd(SCRIPT, "--publish", check=False).returncode, 0)
