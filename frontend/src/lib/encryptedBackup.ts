import {
  MAX_BACKUP_BYTES,
  parseAndValidateWorkspaceBackup,
  type WorkspaceBackupEnvelope,
} from "./localWorkspaceStore.ts";

export const ENCRYPTED_BACKUP_FORMAT = "canto-encrypted-backup" as const;
export const ENCRYPTED_BACKUP_VERSION = 1 as const;
export const MIN_PASSPHRASE_LENGTH = 10;
export const DEFAULT_PBKDF2_ITERATIONS = 600_000;
export const MIN_PBKDF2_ITERATIONS = 100_000;
export const MAX_PBKDF2_ITERATIONS = 2_000_000;

const SALT_BYTES = 16;
const IV_BYTES = 12;
const BASE64_CHUNK_SIZE = 0x8000;

export type BackupCryptoErrorCode =
  | "INVALID_PASSPHRASE"
  | "INVALID_BACKUP"
  | "WRONG_PASSPHRASE"
  | "PAYLOAD_TOO_LARGE"
  | "CRYPTO_UNAVAILABLE";

export class BackupCryptoError extends Error {
  readonly code: BackupCryptoErrorCode;

  constructor(code: BackupCryptoErrorCode, message: string) {
    super(message);
    this.name = "BackupCryptoError";
    this.code = code;
  }
}

export interface EncryptedBackupContainer {
  format: typeof ENCRYPTED_BACKUP_FORMAT;
  version: typeof ENCRYPTED_BACKUP_VERSION;
  kdf: {
    alg: "PBKDF2-SHA256";
    iterations: number;
    salt_b64: string;
  };
  cipher: {
    alg: "AES-256-GCM";
    iv_b64: string;
  };
  ciphertext_b64: string;
}

export interface BackupEnvelopeSummary {
  schema_version: number;
  exported_at: string;
  applications: number;
  proof_items: number;
  interview_debriefs: number;
  questions: number;
}

function getSubtleCrypto(): SubtleCrypto {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) {
    throw new BackupCryptoError(
      "CRYPTO_UNAVAILABLE",
      "Browser encryption (Web Crypto) is unavailable in this context.",
    );
  }
  return subtle;
}

function buildAad(iterations: number): Uint8Array<ArrayBuffer> {
  const encoded = new TextEncoder().encode(
    `${ENCRYPTED_BACKUP_FORMAT}:v${ENCRYPTED_BACKUP_VERSION}:PBKDF2-SHA256:${iterations}:AES-256-GCM`,
  );
  const copy = new Uint8Array(encoded.byteLength);
  copy.set(encoded);
  return copy;
}

function toArrayBufferView(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy;
}

function bytesToBase64(bytes: Uint8Array): string {
  const chunks: string[] = [];
  for (let i = 0; i < bytes.length; i += BASE64_CHUNK_SIZE) {
    const slice = bytes.subarray(i, i + BASE64_CHUNK_SIZE);
    chunks.push(String.fromCharCode(...slice));
  }
  return btoa(chunks.join(""));
}

function base64ToBytes(b64: unknown, fieldName: string): Uint8Array<ArrayBuffer> {
  if (typeof b64 !== "string" || !b64.length) {
    throw new BackupCryptoError("INVALID_BACKUP", `Backup is missing ${fieldName}.`);
  }
  if (!/^[A-Za-z0-9+/]+={0,2}$/.test(b64) || b64.length % 4 !== 0) {
    throw new BackupCryptoError("INVALID_BACKUP", `Backup contains malformed ${fieldName}.`);
  }
  let binary: string;
  try {
    binary = atob(b64);
  } catch {
    throw new BackupCryptoError("INVALID_BACKUP", `Backup contains malformed ${fieldName}.`);
  }
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  return val !== null && typeof val === "object" && !Array.isArray(val);
}

function assertByteLimit(raw: string): void {
  if (raw.length > MAX_BACKUP_BYTES) {
    throw new BackupCryptoError(
      "PAYLOAD_TOO_LARGE",
      "Backup file exceeds the 15 MB limit.",
    );
  }
  const byteLen = new TextEncoder().encode(raw).byteLength;
  if (byteLen > MAX_BACKUP_BYTES) {
    throw new BackupCryptoError(
      "PAYLOAD_TOO_LARGE",
      "Backup file exceeds the 15 MB limit.",
    );
  }
}

export function validatePassphrase(passphrase: string): string | null {
  if (typeof passphrase !== "string" || !passphrase.trim()) {
    return "Enter a passphrase to protect this backup.";
  }
  if (passphrase.trim().length < MIN_PASSPHRASE_LENGTH) {
    return `Use at least ${MIN_PASSPHRASE_LENGTH} non-whitespace characters for your passphrase.`;
  }
  return null;
}

export function isEncryptedBackupText(raw: string): boolean {
  if (typeof raw !== "string" || !raw.trim() || raw.length > MAX_BACKUP_BYTES) {
    return false;
  }
  try {
    const parsed: unknown = JSON.parse(raw, (key, value) =>
      key === "__proto__" || key === "constructor" || key === "prototype" ? undefined : value,
    );
    return isPlainRecord(parsed) && parsed.format === ENCRYPTED_BACKUP_FORMAT;
  } catch {
    return false;
  }
}

async function deriveAesKey(
  passphrase: string,
  salt: Uint8Array<ArrayBuffer>,
  iterations: number,
  usage: "encrypt" | "decrypt",
): Promise<CryptoKey> {
  const subtle = getSubtleCrypto();
  const keyMaterial = await subtle.importKey(
    "raw",
    toArrayBufferView(new TextEncoder().encode(passphrase)),
    "PBKDF2",
    false,
    ["deriveKey"],
  );
  return subtle.deriveKey(
    {
      name: "PBKDF2",
      hash: "SHA-256",
      salt,
      iterations,
    },
    keyMaterial,
    {
      name: "AES-GCM",
      length: 256,
    },
    false,
    [usage],
  );
}

export async function encryptWorkspaceBackup(
  envelope: WorkspaceBackupEnvelope,
  passphrase: string,
  options?: { iterations?: number },
): Promise<string> {
  const passErr = validatePassphrase(passphrase);
  if (passErr) {
    throw new BackupCryptoError("INVALID_PASSPHRASE", passErr);
  }
  const iterations = options?.iterations ?? DEFAULT_PBKDF2_ITERATIONS;
  if (
    !Number.isInteger(iterations) ||
    iterations < MIN_PBKDF2_ITERATIONS ||
    iterations > MAX_PBKDF2_ITERATIONS
  ) {
    throw new BackupCryptoError(
      "INVALID_BACKUP",
      "Unsupported encryption iteration count.",
    );
  }

  const subtle = getSubtleCrypto();
  const plaintext = JSON.stringify(envelope);
  const plainBytes = toArrayBufferView(new TextEncoder().encode(plaintext));
  if (plainBytes.byteLength > MAX_BACKUP_BYTES) {
    throw new BackupCryptoError("PAYLOAD_TOO_LARGE", "Backup file exceeds the 15 MB limit.");
  }
  const estimatedSerializedBytes = Math.ceil((plainBytes.byteLength + 16) * 4 / 3) + 512;
  if (estimatedSerializedBytes > MAX_BACKUP_BYTES) {
    throw new BackupCryptoError(
      "PAYLOAD_TOO_LARGE",
      "Encrypted backup would exceed the 15 MB limit.",
    );
  }

  const salt = new Uint8Array(SALT_BYTES);
  const iv = new Uint8Array(IV_BYTES);
  globalThis.crypto.getRandomValues(salt);
  globalThis.crypto.getRandomValues(iv);

  const key = await deriveAesKey(passphrase, salt, iterations, "encrypt");
  const ciphertextBuffer = await subtle.encrypt(
    {
      name: "AES-GCM",
      iv,
      additionalData: buildAad(iterations),
      tagLength: 128,
    },
    key,
    plainBytes,
  );

  const container: EncryptedBackupContainer = {
    format: ENCRYPTED_BACKUP_FORMAT,
    version: ENCRYPTED_BACKUP_VERSION,
    kdf: {
      alg: "PBKDF2-SHA256",
      iterations,
      salt_b64: bytesToBase64(salt),
    },
    cipher: {
      alg: "AES-256-GCM",
      iv_b64: bytesToBase64(iv),
    },
    ciphertext_b64: bytesToBase64(new Uint8Array(ciphertextBuffer)),
  };

  const serialized = JSON.stringify(container, null, 2);
  assertByteLimit(serialized);
  return serialized;
}

export async function decryptWorkspaceBackup(
  raw: string,
  passphrase: string,
): Promise<WorkspaceBackupEnvelope> {
  if (typeof raw !== "string" || !raw.trim()) {
    throw new BackupCryptoError("INVALID_BACKUP", "Backup file is empty.");
  }
  assertByteLimit(raw);
  if (typeof passphrase !== "string" || !passphrase) {
    throw new BackupCryptoError("INVALID_PASSPHRASE", "Enter your backup passphrase to unlock this file.");
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw, (key, value) =>
      key === "__proto__" || key === "constructor" || key === "prototype" ? undefined : value,
    );
  } catch {
    throw new BackupCryptoError("INVALID_BACKUP", "Backup file is truncated or not valid JSON.");
  }

  if (
    !isPlainRecord(parsed) ||
    parsed.format !== ENCRYPTED_BACKUP_FORMAT ||
    parsed.version !== ENCRYPTED_BACKUP_VERSION ||
    !isPlainRecord(parsed.kdf) ||
    !isPlainRecord(parsed.cipher)
  ) {
    throw new BackupCryptoError(
      "INVALID_BACKUP",
      "Unsupported encrypted Canto backup format or version.",
    );
  }

  const iterations = parsed.kdf.iterations;
  if (
    parsed.kdf.alg !== "PBKDF2-SHA256" ||
    typeof iterations !== "number" ||
    !Number.isInteger(iterations) ||
    iterations < MIN_PBKDF2_ITERATIONS ||
    iterations > MAX_PBKDF2_ITERATIONS
  ) {
    throw new BackupCryptoError("INVALID_BACKUP", "Unsupported backup key derivation settings.");
  }
  if (parsed.cipher.alg !== "AES-256-GCM") {
    throw new BackupCryptoError("INVALID_BACKUP", "Unsupported backup cipher.");
  }

  const salt = base64ToBytes(parsed.kdf.salt_b64, "salt");
  const iv = base64ToBytes(parsed.cipher.iv_b64, "IV");
  const ciphertext = base64ToBytes(parsed.ciphertext_b64, "ciphertext");
  if (salt.byteLength !== SALT_BYTES) {
    throw new BackupCryptoError("INVALID_BACKUP", "Backup salt length is invalid.");
  }
  if (iv.byteLength !== IV_BYTES) {
    throw new BackupCryptoError("INVALID_BACKUP", "Backup IV length is invalid.");
  }
  if (ciphertext.byteLength < 16) {
    throw new BackupCryptoError("INVALID_BACKUP", "Backup ciphertext is truncated.");
  }

  const subtle = getSubtleCrypto();
  const key = await deriveAesKey(passphrase, salt, iterations, "decrypt");
  let plainBuffer: ArrayBuffer;
  try {
    plainBuffer = await subtle.decrypt(
      {
        name: "AES-GCM",
        iv,
        additionalData: buildAad(iterations),
        tagLength: 128,
      },
      key,
      ciphertext,
    );
  } catch {
    throw new BackupCryptoError(
      "WRONG_PASSPHRASE",
      "Wrong passphrase or tampered backup file. No workspace data was changed.",
    );
  }

  const plainText = new TextDecoder().decode(plainBuffer);
  return parseAndValidateWorkspaceBackup(plainText);
}

export function summarizeBackupEnvelope(
  envelope: WorkspaceBackupEnvelope,
): BackupEnvelopeSummary {
  const debriefs = Array.isArray(envelope.interview_debriefs)
    ? envelope.interview_debriefs
    : [];
  let questions = 0;
  for (const d of debriefs) {
    questions += Array.isArray(d.questions) ? d.questions.length : 0;
  }
  return {
    schema_version: envelope.schema_version,
    exported_at: envelope.exported_at,
    applications: envelope.applications.length,
    proof_items: envelope.proof_items.length,
    interview_debriefs: debriefs.length,
    questions,
  };
}
