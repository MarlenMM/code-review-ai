/** Run in a disposable profile. Short paths avoid the macOS socket limit. */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import * as path from "node:path";
import { runTests } from "@vscode/test-electron";

async function main(): Promise<void> {
  const extensionDevelopmentPath = path.resolve(__dirname, "../../");
  const workspace = process.env.CODE_REVIEW_AI_TEST_WORKSPACE ?? extensionDevelopmentPath;
  const mac = process.platform === "darwin";
  const profile = mkdtempSync(path.join(mac ? "/tmp" : tmpdir(), "crai-"));
  try {
    await runTests({
      vscodeExecutablePath: process.env.CODE_REVIEW_AI_TEST_VSCODE,
      extensionDevelopmentPath,
      extensionTestsPath: path.resolve(__dirname, "./suite/index"),
      launchArgs: [
        workspace, "--disable-extensions", "--disable-telemetry", "--skip-welcome", "--skip-release-notes",
        ...(mac ? ["--use-mock-keychain"] : []),
        `--user-data-dir=${profile}/user`,
        `--extensions-dir=${profile}/extensions`,
      ],
    });
  } finally {
    rmSync(profile, { recursive: true, force: true, maxRetries: 3 });
  }
}

main().catch((err) => {
  console.error("Integration tests failed:", err);
  process.exit(1);
});
