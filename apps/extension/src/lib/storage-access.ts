type StorageLike = {
  storage?: { local?: { setAccessLevel?: (o: { accessLevel: "TRUSTED_CONTEXTS" }) => Promise<void> } };
};

/**
 * Chrome lets content scripts read chrome.storage.local by default. The API key lives there and
 * only the service worker and the options page (both trusted contexts) need it, so close it to
 * untrusted contexts. Older browsers have no setAccessLevel: then nothing changes.
 */
export async function restrictStorage(c: StorageLike): Promise<boolean> {
  const local = c.storage?.local;
  if (typeof local?.setAccessLevel !== "function") return false;
  try {
    await local.setAccessLevel({ accessLevel: "TRUSTED_CONTEXTS" });
    return true;
  } catch {
    return false;
  }
}
