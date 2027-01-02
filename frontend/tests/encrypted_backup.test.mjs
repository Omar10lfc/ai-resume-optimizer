import test from "node:test";
import assert from "node:assert/strict";

import {
  DEFAULT_PBKDF2_ITERATIONS,
  ENCRYPTED_BACKUP_FORMAT,
  ENCRYPTED_BACKUP_VERSION,
  MIN_PASSPHRASE_LENGTH,
  BackupCryptoError,
  decryptWorkspaceBackup,
  encryptWorkspaceBackup,
  isEncryptedBackupText,
  summarizeBackupEnvelope,
  validatePassphrase,
} from "../src/lib/encryptedBackup.ts";
import {
  MAX_BACKUP_BYTES,
  MAX_BACKUP_PROOF_ITEMS,
  MAX_BACKUP_RUNS_PER_APP,
  MAX_LOCAL_PROOF_ITEMS,
  MAX_RUNS_PER_APP,
  clearLocalWorkspace,
  createLocalDebrief,
  createLocalVaultItem,
  exportLocalWorkspaceBackup,
  importLocalWorkspaceBackup,
  listLocalApplicationsPage,
  listLocalDebriefs,
  listLocalVaultItems,
  parseAndValidateWorkspaceBackup,
  recordLocalApplicationAttempt,
  setLocalWorkspaceDriverForTests,
} from "../src/lib/localWorkspaceStore.ts";

function makeMemoryDriver() {
  let saved = null;
  return {
    async read() {
      return saved === null ? null : structuredClone(saved);
    },
    async write(state) {
      saved = structuredClone(state);
    },
    async clear() {
      saved = null;
    },
  };
}

test("encryptWorkspaceBackup and decryptWorkspaceBackup roundtrip v2 envelope with debriefs", async () => {
  const envelope = {
    format: "canto-workspace-backup",
    schema_version: 2,
    exported_at: "2027-01-02T00:00:00.000Z",
    applications: [
      {
        id: 1,
        title: "Staff Engineer at Northstar",
        job_text: "Lead distributed systems reliability.",
        resume_text: "Built multi-region queues.",
        status: "interviewing",
        note: "Strong HM screen",
        company_values: "Ownership",
        applied_at: 1767225600,
        created_at: 1767139200,
        updated_at: 1767225600,
        cover_letter_text: "Hello team.",
        artifact_paths: [],
        runs: [],
      },
    ],
    proof_items: [
      {
        id: 2,
        title: "Latency cut",
        story: "Cut p99 latency by 42%.",
        skills: ["Postgres", "Go"],
        story_lens: "success",
        source_app_id: 1,
        created_at: 1767139200,
        updated_at: 1767139200,
      },
    ],
    interview_debriefs: [
      {
        id: 3,
        application_id: 1,
        round_label: "System design",
        interviewed_at: 1767225600,
        interviewer_names: "Samira Ali",
        raw_thoughts: "Secret salary hint and team priorities.",
        questions: [
          {
            id: "q-1",
            prompt: "How would you handle hot shards?",
            category: "system_design",
            stumped_me: true,
            my_answer: "Consistent hashing.",
            better_next_time: "Add virtual nodes and write shedding.",
            tags: ["scaling"],
          },
        ],
        landed_vault_ids: [2],
        flat_vault_ids: [],
        next_step_note: "Send follow-up note.",
        created_at: 1767225600,
        updated_at: 1767225600,
      },
    ],
  };

  const encrypted = await encryptWorkspaceBackup(envelope, "strong-passphrase-42", {
    iterations: 100_000,
  });
  assert.equal(isEncryptedBackupText(encrypted), true);
  assert.equal(encrypted.includes("Northstar"), false);
  assert.equal(encrypted.includes("Secret salary hint"), false);

  const container = JSON.parse(encrypted);
  assert.equal(container.format, ENCRYPTED_BACKUP_FORMAT);
  assert.equal(container.version, ENCRYPTED_BACKUP_VERSION);
  assert.equal(container.kdf.alg, "PBKDF2-SHA256");
  assert.equal(container.kdf.iterations, 100_000);
  assert.equal(Buffer.from(container.kdf.salt_b64, "base64").length, 16);
  assert.equal(container.cipher.alg, "AES-256-GCM");
  assert.equal(Buffer.from(container.cipher.iv_b64, "base64").length, 12);

  const decrypted = await decryptWorkspaceBackup(encrypted, "strong-passphrase-42");
  assert.equal(decrypted.schema_version, 2);
  assert.equal(decrypted.applications[0].title, "Staff Engineer at Northstar");
  assert.equal(decrypted.proof_items[0].title, "Latency cut");
  assert.equal(decrypted.interview_debriefs[0].raw_thoughts, "Secret salary hint and team priorities.");
  assert.equal(decrypted.interview_debriefs[0].questions[0].better_next_time, "Add virtual nodes and write shedding.");

  assert.deepEqual(summarizeBackupEnvelope(decrypted), {
    schema_version: 2,
    exported_at: "2027-01-02T00:00:00.000Z",
    applications: 1,
    proof_items: 1,
    interview_debriefs: 1,
    questions: 1,
  });

  // Default iterations lock to 600,000 when omitted.
  assert.equal(DEFAULT_PBKDF2_ITERATIONS, 600_000);
});

test("encrypted backup rejects weak passphrases, wrong passphrases, tampering, truncation, and >15 MB", async () => {
  assert.ok(validatePassphrase("short"));
  assert.ok(validatePassphrase("   ".repeat(5)));
  assert.equal(validatePassphrase("a".repeat(MIN_PASSPHRASE_LENGTH)), null);

  const envelope = {
    format: "canto-workspace-backup",
    schema_version: 2,
    exported_at: "2027-01-02T00:00:00.000Z",
    applications: [],
    proof_items: [],
    interview_debriefs: [],
  };

  await assert.rejects(
    () => encryptWorkspaceBackup(envelope, "too-short"),
    (err) => err instanceof BackupCryptoError && err.code === "INVALID_PASSPHRASE",
  );

  const encrypted = await encryptWorkspaceBackup(envelope, "correct-horse-battery", {
    iterations: 100_000,
  });

  // Wrong passphrase
  await assert.rejects(
    () => decryptWorkspaceBackup(encrypted, "wrong-horse-battery"),
    (err) => err instanceof BackupCryptoError && err.code === "WRONG_PASSPHRASE",
  );

  // Tampered ciphertext
  const badCipher = JSON.parse(encrypted);
  const ctBytes = Buffer.from(badCipher.ciphertext_b64, "base64");
  ctBytes[0] ^= 0xff;
  badCipher.ciphertext_b64 = ctBytes.toString("base64");
  await assert.rejects(
    () => decryptWorkspaceBackup(JSON.stringify(badCipher), "correct-horse-battery"),
    (err) => err instanceof BackupCryptoError && err.code === "WRONG_PASSPHRASE",
  );

  // Tampered IV
  const badIv = JSON.parse(encrypted);
  const ivBytes = Buffer.from(badIv.cipher.iv_b64, "base64");
  ivBytes[0] ^= 0x01;
  badIv.cipher.iv_b64 = ivBytes.toString("base64");
  await assert.rejects(
    () => decryptWorkspaceBackup(JSON.stringify(badIv), "correct-horse-battery"),
    (err) => err instanceof BackupCryptoError && err.code === "WRONG_PASSPHRASE",
  );

  // Tampered salt
  const badSalt = JSON.parse(encrypted);
  const saltBytes = Buffer.from(badSalt.kdf.salt_b64, "base64");
  saltBytes[0] ^= 0x01;
  badSalt.kdf.salt_b64 = saltBytes.toString("base64");
  await assert.rejects(
    () => decryptWorkspaceBackup(JSON.stringify(badSalt), "correct-horse-battery"),
    (err) => err instanceof BackupCryptoError && err.code === "WRONG_PASSPHRASE",
  );

  // Tampered kdf.iterations (AAD mismatch)
  const badIter = JSON.parse(encrypted);
  badIter.kdf.iterations = 100_001;
  await assert.rejects(
    () => decryptWorkspaceBackup(JSON.stringify(badIter), "correct-horse-battery"),
    (err) => err instanceof BackupCryptoError && err.code === "WRONG_PASSPHRASE",
  );

  // Truncated / malformed JSON
  await assert.rejects(
    () => decryptWorkspaceBackup(encrypted.slice(0, 40), "correct-horse-battery"),
    (err) => err instanceof BackupCryptoError && err.code === "INVALID_BACKUP",
  );

  // Prototype pollution key ignored & invalid envelope rejected
  const protoHostile =
    '{"format":"canto-encrypted-backup","version":1,"__proto__":{"polluted":true},"kdf":{"alg":"PBKDF2-SHA256","iterations":100000,"salt_b64":"AAAAAAAAAAAAAAAAAAAAAA=="},"cipher":{"alg":"AES-256-GCM","iv_b64":"AAAAAAAAAAAAAAAA"},"ciphertext_b64":"AAAA"}';
  await assert.rejects(() => decryptWorkspaceBackup(protoHostile, "correct-horse-battery"));
  assert.equal(({}).polluted, undefined);

  // Size limit > 15 MB
  assert.equal(MAX_BACKUP_BYTES, 15 * 1024 * 1024);
  await assert.rejects(
    () => decryptWorkspaceBackup("x".repeat(MAX_BACKUP_BYTES + 10), "correct-horse-battery"),
    (err) => err instanceof BackupCryptoError && err.code === "PAYLOAD_TOO_LARGE",
  );
});

test("localWorkspaceStore v2 encrypted backup export/restore remaps debrief IDs and keeps v1 compat", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    const rec = await recordLocalApplicationAttempt(
      "Staff Data Engineer at Harbor",
      "Built streaming pipelines with Spark and Kafka.",
      "sess-enc-1",
      { score: 85, ats_percentage: 80, llm_quality_score: 90 },
    );
    const proof = await createLocalVaultItem({
      title: "Kafka replay tooling",
      story: "Cut recovery time from 4 hours to 15 minutes.",
      skills: ["Kafka", "Python"],
      source_app_id: rec.app_id,
    });
    await createLocalDebrief(rec.app_id, {
      round_label: "Hiring manager",
      interviewed_at: 1767225600,
      raw_thoughts: "Strong engineering ownership.",
      questions: [
        {
          id: "q-hm-1",
          prompt: "Tell me about a high-stakes migration.",
          category: "behavioral",
          stumped_me: false,
          better_next_time: "Lead with outage risk avoided.",
          tags: ["leadership"],
        },
      ],
      landed_vault_ids: [proof.id],
      flat_vault_ids: [],
    });

    const exported = await exportLocalWorkspaceBackup();
    assert.equal(exported.schema_version, 2);
    assert.equal(exported.interview_debriefs.length, 1);

    const encrypted = await encryptWorkspaceBackup(exported, "vault-backup-pass-99", {
      iterations: 100_000,
    });

    // Clear and fail with wrong passphrase — must leave store empty.
    await clearLocalWorkspace();
    await assert.rejects(() => decryptWorkspaceBackup(encrypted, "wrong-passphrase-99"));
    assert.equal((await listLocalApplicationsPage({ limit: 10 })).applications.length, 0);

    // Decrypt with right passphrase and restore.
    const decrypted = await decryptWorkspaceBackup(encrypted, "vault-backup-pass-99");
    const restored = await importLocalWorkspaceBackup(decrypted);
    assert.deepEqual(restored, {
      applications_added: 1,
      proof_items_added: 1,
      debriefs_added: 1,
    });

    const apps = (await listLocalApplicationsPage({ limit: 10 })).applications;
    const proofs = await listLocalVaultItems();
    const debriefs = await listLocalDebriefs(apps[0].id);
    assert.equal(debriefs.length, 1);
    assert.deepEqual(debriefs[0].landed_vault_ids, [proofs[0].id]);

    // Second import is idempotent.
    const second = await importLocalWorkspaceBackup(decrypted);
    assert.deepEqual(second, {
      applications_added: 0,
      proof_items_added: 0,
      debriefs_added: 0,
    });

    // Unencrypted v1 payload (no interview_debriefs) still imports cleanly.
    const v1 = JSON.stringify({
      format: "canto-workspace-backup",
      schema_version: 1,
      exported_at: "2026-12-01T00:00:00.000Z",
      applications: [
        {
          id: 99,
          title: "Platform Engineer at River",
          job_text: "Own Kubernetes platform tooling.",
          resume_text: "",
          status: "saved",
          runs: [],
        },
      ],
      proof_items: [],
    });
    const v1Res = await importLocalWorkspaceBackup(v1);
    assert.deepEqual(v1Res, {
      applications_added: 1,
      proof_items_added: 0,
      debriefs_added: 0,
    });
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("backup validator preserves SQLite caps (25 runs/app, 250+ proof items) while local store keeps IndexedDB caps", async () => {
  assert.equal(MAX_BACKUP_RUNS_PER_APP, 25);
  assert.equal(MAX_BACKUP_PROOF_ITEMS, 500);

  const runs = Array.from({ length: 25 }, (_, i) => ({
    id: i + 1,
    session_id: `sess-cap-${i + 1}`,
    score: 80,
    ats_percentage: 75,
    llm_quality_score: 85,
    created_at: 1767225600 + i,
  }));
  const proofItems = Array.from({ length: 250 }, (_, i) => ({
    id: i + 1,
    title: `Proof story ${i + 1}`,
    story: `Delivered measurable improvement #${i + 1}.`,
    skills: ["TypeScript"],
    story_lens: "brag",
    created_at: 1767225600 + i,
    updated_at: 1767225600 + i,
  }));

  const raw = JSON.stringify({
    format: "canto-workspace-backup",
    schema_version: 2,
    exported_at: "2027-01-02T00:00:00.000Z",
    applications: [
      {
        id: 1,
        title: "Principal Engineer at Scale",
        job_text: "Lead platform architecture.",
        resume_text: "Built reliable services.",
        status: "tailored",
        runs,
      },
    ],
    proof_items: proofItems,
    interview_debriefs: [],
  });

  const validated = parseAndValidateWorkspaceBackup(raw);
  assert.equal(validated.applications[0].runs.length, 25);
  assert.equal(validated.proof_items.length, 250);

  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    const res = await importLocalWorkspaceBackup(raw);
    assert.equal(res.applications_added, 1);
    assert.equal(res.proof_items_added, MAX_LOCAL_PROOF_ITEMS);

    const exported = await exportLocalWorkspaceBackup();
    assert.equal(exported.applications[0].runs.length, MAX_RUNS_PER_APP);
    assert.equal(exported.proof_items.length, MAX_LOCAL_PROOF_ITEMS);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});
