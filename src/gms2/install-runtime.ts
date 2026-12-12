/**
 * Copyright 2026, Opera Norway AS
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at:
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { createHash } from "node:crypto";
import { promisify } from "node:util";
import type { Cache } from "~/cache";
import { exists, type Context } from "~/context";
import type { Log } from "~/log";
import { KnownError } from "~/error";
import type { Target } from "~/target";
import {
  IGOR_PLATFORM_DIRS,
  installRuntime,
  listRuntimes,
  ModuleSchema,
  type Module,
} from "~/igor";
import { z } from "zod";
import {
  gms2VersionSchema,
  gms2VersionSatisfies,
  gms2VersionCompare,
  type Gms2VersionPartial,
  gms2VersionToString,
  type Gms2Version,
} from "~/toolchain";

const receiptSchema = z.record(z.string(), z.unknown());

// The runtime patches below match exact code and do nothing when it has
// changed, so each one logs what it did.
export function logPatch(
  log: Log,
  name: string,
  result: "applied" | "already applied" | "skipped",
) {
  if (result === "skipped") {
    log.warn(`${name}: skipped, the code it patches has changed`);
  } else {
    log.success(`${name}: ${result}`);
  }
}

// The stock runner only applies YYDisplayLayout (display cutout mode) on
// Android 14+, even though the underlying APIs exist since Android 11.
async function patchRunnerCutoutGate(
  ctx: Context,
  log: Log,
  runtimeLocation: string,
) {
  const runnerActivity = ctx.path.join(
    runtimeLocation,
    "android",
    "runner",
    "ProjectFiles",
    "src",
    "main",
    "java",
    "YYAndroidPackageDomain",
    "YYAndroidPackageCompany",
    "YYAndroidPackageProduct",
    "RunnerActivity.java",
  );
  if (!(await exists(ctx, runnerActivity))) {
    return;
  }
  const source = await ctx.fs.readFile(runnerActivity, "utf-8");
  const patched = source.replace(
    /if \(Build\.VERSION\.SDK_INT >= 34\)(\s*_DisplayLayout = SetEdgeToEdge\(\);)/,
    "if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R)$1",
  );
  const name = "RunnerActivity.java cutout mode on Android 11+";
  if (patched !== source) {
    await ctx.fs.writeFile(runnerActivity, patched);
    logPatch(log, name, "applied");
  } else if (
    /if \(Build\.VERSION\.SDK_INT >= Build\.VERSION_CODES\.R\)\s*_DisplayLayout = SetEdgeToEdge\(\);/.test(
      source,
    )
  ) {
    logPatch(log, name, "already applied");
  } else {
    logPatch(log, name, "skipped");
  }
}

// The stock runner lets GLSurfaceView destroy the EGL context on every pause,
// forcing a full EGL/shader re-initialisation each time the app returns from
// the background (part of the multi-second Android resume freeze).
async function patchRunnerPreserveEglContext(
  ctx: Context,
  log: Log,
  runtimeLocation: string,
) {
  const glSurfaceView = ctx.path.join(
    runtimeLocation,
    "android",
    "runner",
    "ProjectFiles",
    "src",
    "main",
    "java",
    "YYAndroidPackageDomain",
    "YYAndroidPackageCompany",
    "YYAndroidPackageProduct",
    "DemoGLSurfaceView.java",
  );
  if (!(await exists(ctx, glSurfaceView))) {
    return;
  }
  const source = await ctx.fs.readFile(glSurfaceView, "utf-8");
  const name = "DemoGLSurfaceView.java preserve EGL context on pause";
  if (source.includes("setPreserveEGLContextOnPause")) {
    logPatch(log, name, "already applied");
    return;
  }
  const patched = source.replace(
    /(super\(context, attrs\);)/,
    "$1\n\n\t\tsetPreserveEGLContextOnPause(true);",
  );
  if (patched !== source) {
    await ctx.fs.writeFile(glSurfaceView, patched);
    logPatch(log, name, "applied");
  } else {
    logPatch(log, name, "skipped");
  }
}

// Java_com_yoyogames_runner_RunnerJNILib_Resume (in GameMakerM.o of the arm64
// YYC libyoyo.a) always tears down GPU state: g_AndroidResume, currenttargets,
// currentDepthBuffer and clearRenderBufferStack(). The next Process() sees the
// flag and restores everything the teardown invalidated - re-uploading every
// texture, which re-decompresses every BZ2 texture page and costs seconds. If
// the EGL context survived the pause none of it is needed, but teardown and
// restore are a matched pair: skipping only the restore leaves the renderer
// unable to produce a flippable frame and onDrawFrame spins on !canFlip().
//
// Resume(int) takes an int that the native code never reads, so these rewrites
// make the teardown all-or-nothing on it. RunnerActivity passes 0 on a normal
// resume; patchRunnerContextLossRecovery passes 1 from onSurfaceCreated, which
// GLSurfaceView invokes only when the EGL context was really recreated.
//
// A non-zero argument also branches past the audio calls, because that path
// runs on the GL thread: calling Audio_DeviceResume there races the AAudio
// mixer callback and segfaults in aluMixData. Audio is already live at that
// point anyway - a lost context does not imply a suspended audio device.
//
// Nothing latches the signal in Java because g_AndroidResume itself is the
// latch: Process() only runs in eState.Process and clears the flag when it
// consumes it, and a 0 argument now skips the store entirely, so a pending
// signal survives any number of ordinary resumes.
//
// Only relocation-free instructions are rewritten (the linker re-encodes
// relocated words), and the frame pointer is left intact because the unwind
// tables are frame-pointer based. armv7 has no spare slot before the first
// call to stash the argument without destroying its frame pointer, and x86_64
// loses the argument in %edx at the first call, so both stay stock.
const RESUME_SIGNATURE = [
  0xa9be7bfd, 0xf9000bf3, 0x910003fd, 0x90000008, 0xaa0003e1, 0xf9400108,
  0xb9400108, 0x2a0803e0, 0x94000000, 0x90000008, 0x90000001, 0x91000021,
  0xf9400108, 0xf9400113, 0xf9400268, 0xaa1303e0, 0xf9400d08, 0xd63f0100,
  0x94000000, 0x94000000, 0x94000000, 0x90000008, 0x52800029, 0x9000000a,
  0xf9400108, 0xf940014a, 0x9280000b, 0x39000109,
];

//   +0x04  str x19,[sp,#0x10] -> stp x19,x20,[sp,#0x10]  (+0x18 is padding)
//   +0x18  ldr w8,[x8]        -> ldr w0,[x8]             (frees the next slot)
//   +0x1c  mov w0,w8          -> mov w20,w2              (env is already in x1)
//   +0x44  blr x8             -> cbnz w20,+0x54          (skip log + audio)
//   +0x58  mov w9,#1          -> cbz  w20,+0x88          (skip GPU teardown)
//   +0x6c  strb w9,[x8]       -> strb w20,[x8]
//   +0x9c  ldr x19,[sp,#0x10] -> ldp x19,x20,[sp,#0x10]
const RESUME_REWRITES: readonly (readonly [number, number, number])[] = [
  [0x04, 0xf9000bf3, 0xa90153f3],
  [0x18, 0xb9400108, 0xb9400100],
  [0x1c, 0x2a0803e0, 0x2a0203f4],
  [0x44, 0xd63f0100, 0x35000094],
  [0x58, 0x52800029, 0x34000194],
  [0x6c, 0x39000109, 0x39000114],
  [0x9c, 0xf9400bf3, 0xa94153f3],
];

// Where RunnerJNILib_Resume starts in the archive, or -1. Column 1 of
// RESUME_REWRITES finds the stock function, column 2 the patched one.
function findResume(data: Buffer, column: 1 | 2): number {
  const words = [...RESUME_SIGNATURE];
  for (const rewrite of RESUME_REWRITES) {
    if (rewrite[0] < words.length * 4) {
      words[rewrite[0] / 4] = rewrite[column];
    }
  }
  const signature = Buffer.alloc(words.length * 4);
  words.forEach((word, i) => {
    signature.writeUInt32LE(word, i * 4);
  });
  const base = data.indexOf(signature);
  if (base === -1 || data.indexOf(signature, base + 1) !== -1) {
    return -1;
  }
  for (const rewrite of RESUME_REWRITES) {
    if (data.readUInt32LE(base + rewrite[0]) !== rewrite[column]) {
      return -1;
    }
  }
  return base;
}

// Returns whether the archive now has the patched function.
async function patchRunnerResumeTeardown(
  ctx: Context,
  log: Log,
  runtimeLocation: string,
): Promise<boolean> {
  const archive = ctx.path.join(
    runtimeLocation,
    "yyc",
    "android",
    "arm64-v8a",
    "lib",
    "libyoyo.a",
  );
  if (!(await exists(ctx, archive))) {
    return false;
  }
  const name = "arm64 libyoyo.a skip resume teardown";
  const data = await ctx.fs.readFile(archive);
  if (findResume(data, 2) !== -1) {
    logPatch(log, name, "already applied");
    return true;
  }
  const base = findResume(data, 1);
  if (base === -1) {
    logPatch(log, name, "skipped");
    return false;
  }
  for (const [offset, , replacement] of RESUME_REWRITES) {
    data.writeUInt32LE(replacement, base + offset);
  }
  await ctx.fs.writeFile(archive, data);
  logPatch(log, name, "applied");
  return true;
}

// Companion to patchRunnerResumeTeardown. GLSurfaceView calls onSurfaceCreated
// only when the EGL context was actually recreated, which makes its re-create
// branch the one reliable context-loss signal available to the runner; stock
// leaves that branch empty and relies on every resume rebuilding regardless.
//
// The stock native Resume ignores its argument, so without the libyoyo.a patch
// this call would tear down twice and resume audio on the GL thread. It's only
// added when that patch is in, and removed otherwise, since older versions of
// this code added it regardless.
const RESUME_CALL = "\t    \tRunnerJNILib.Resume(1);\n";

async function patchRunnerContextLossRecovery(
  ctx: Context,
  log: Log,
  runtimeLocation: string,
  teardownPatched: boolean,
) {
  for (const file of ["DemoRenderer.java", "DemoRendererGL2.java"]) {
    const rendererPath = ctx.path.join(
      runtimeLocation,
      "android",
      "runner",
      "ProjectFiles",
      "src",
      "main",
      "java",
      "YYAndroidPackageDomain",
      "YYAndroidPackageCompany",
      "YYAndroidPackageProduct",
      file,
    );
    if (!(await exists(ctx, rendererPath))) {
      continue;
    }
    const source = await ctx.fs.readFile(rendererPath, "utf-8");
    const name = `${file} Resume(1) on context loss`;
    if (!teardownPatched) {
      if (source.includes(RESUME_CALL)) {
        await ctx.fs.writeFile(rendererPath, source.replace(RESUME_CALL, ""));
        log.warn(`${name}: removed, libyoyo.a is not patched`);
      } else {
        log.warn(`${name}: skipped, libyoyo.a is not patched`);
      }
      continue;
    }
    if (source.includes(RESUME_CALL)) {
      logPatch(log, name, "already applied");
      continue;
    }
    const patched = source.replace(
      /(Log\.i\("yoyo", "onSurfaceCreated\(\) aborted on re-create[^\n]*\n)/,
      `$1${RESUME_CALL}`,
    );
    if (patched !== source) {
      await ctx.fs.writeFile(rendererPath, patched);
      logPatch(log, name, "applied");
    } else {
      logPatch(log, name, "skipped");
    }
  }
}

async function installationFixup(ctx: Context, runtimeLocation: string) {
  const log = ctx.makeTaskLogger("Patching Android runner", {
    noCollapse: true,
  });
  await patchRunnerCutoutGate(ctx, log, runtimeLocation);
  await patchRunnerPreserveEglContext(ctx, log, runtimeLocation);
  const teardownPatched = await patchRunnerResumeTeardown(
    ctx,
    log,
    runtimeLocation,
  );
  await patchRunnerContextLossRecovery(
    ctx,
    log,
    runtimeLocation,
    teardownPatched,
  );
  if (ctx.process.platform === "win32") {
    return;
  }
  const binDir = ctx.path.join(runtimeLocation, "bin");
  await chmodRecursive(ctx, binDir);
  const gradlew = ctx.path.join(
    runtimeLocation,
    "android",
    "runner",
    "gradle",
    "gradlew",
  );
  if (await exists(ctx, gradlew)) {
    await ctx.fs.chmod(gradlew, 0o755);
  }
  if (ctx.process.platform === "darwin") {
    await extractDmgs(ctx, runtimeLocation);
  }
}

// FIXME: Igor should do this...
async function extractDmgs(ctx: Context, runtimeLocation: string) {
  const macDir = ctx.path.join(runtimeLocation, "mac");
  let entries: string[];
  try {
    entries = await ctx.fs.readdir(macDir);
  } catch {
    return;
  }
  const dmgs = entries.filter((e) => e.endsWith(".dmg"));
  for (const dmg of dmgs) {
    const dmgPath = ctx.path.join(macDir, dmg);
    const exec = promisify(ctx.child_process.execFile);

    // Mount the DMG
    const { stdout: mountOut } = await exec("hdiutil", [
      "attach",
      dmgPath,
      "-nobrowse",
      "-readonly",
      "-plist",
    ]);

    // Parse plist output to find mount point
    const mountPointMatch =
      /<key>mount-point<\/key>\s*<string>([^<]+)<\/string>/.exec(mountOut);
    if (!mountPointMatch?.[1]) {
      continue;
    }
    const mountPoint: string = mountPointMatch[1];

    try {
      // Find .app bundles in the mounted volume
      const volumeEntries = await ctx.fs.readdir(mountPoint);
      for (const entry of volumeEntries) {
        if (entry.endsWith(".app")) {
          const src = ctx.path.join(mountPoint, entry);
          const dest = ctx.path.join(macDir, entry);
          if (await exists(ctx, dest)) {
            continue;
          }
          await exec("cp", ["-R", src, dest]);
        }
      }
    } finally {
      await exec("hdiutil", ["detach", mountPoint, "-quiet"]);
    }
  }
}

async function chmodRecursive(ctx: Context, dir: string) {
  const entries = await ctx.fs.readdir(dir, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = ctx.path.join(dir, entry.name);
    if (entry.isDirectory()) {
      await chmodRecursive(ctx, fullPath);
    } else {
      await ctx.fs.chmod(fullPath, 0o755);
    }
  }
}

function parseRuntimeVersionFromDirName(
  name: string,
): Gms2VersionPartial | undefined {
  const versionStr = name.replace(/^runtime-/, "");
  const result = gms2VersionSchema.safeParse(versionStr);
  return result.success ? result.data : undefined;
}

async function findRuntimeLocation(
  ctx: Context,
  runtimeDir: string,
  version?: Gms2VersionPartial,
): Promise<string | undefined> {
  const entries = await ctx.fs.readdir(runtimeDir);
  const candidates = entries
    .flatMap((name) => {
      // Ignore directories that we fail to parse
      const dirVersion = parseRuntimeVersionFromDirName(name);
      // TODO: log warning!
      if (dirVersion === undefined) {
        return [];
      }
      // If a version was specified, we should only include runtimes that satisfies that version!
      if (version && !gms2VersionSatisfies(dirVersion, version)) {
        return [];
      }
      return [{ name, version: dirVersion }];
    })
    // Most recent version first
    .sort((a, b) => gms2VersionCompare(b.version, a.version));

  if (candidates.length === 0) {
    return undefined;
  }

  // eslint-disable-next-line @typescript-eslint/no-non-null-assertion
  return ctx.path.join(runtimeDir, candidates[0]!.name);
}

// Igor's RSS feeds for runtimes. We hard-code these rather than using Igor's
// defaults because the default points at the discontinued monthlies feed.
const RUNTIME_FEEDS = {
  lts2026: {
    url: "https://gms.yoyogames.com/Zeus-Runtime-LTS2026.rss",
    label: "LTS 2026",
  },
  monthly: {
    url: "https://gms.yoyogames.com/Zeus-Runtime.rss",
    label: "Monthly",
  },
  beta: {
    url: "https://gms.yoyogames.com/Zeus-Runtime-NuBeta.rss",
    label: "Beta",
  },
} as const;

// With no version constraint, always pull the latest from LTS2026. With a
// constraint, try LTS2026 first and then monthly and then
// fall back to beta. A custom feed is the only one searched.
async function resolveRuntimeFeed(
  ctx: Context,
  {
    igorPath,
    version,
    runtimeFeed,
  }: { igorPath: string; version?: Gms2VersionPartial; runtimeFeed?: string },
): Promise<{ runtimeUrl: string; completeVersion?: Gms2Version }> {
  if (!version) {
    return { runtimeUrl: runtimeFeed ?? RUNTIME_FEEDS.lts2026.url };
  }

  const feeds = runtimeFeed
    ? [{ url: runtimeFeed, label: runtimeFeed }]
    : Object.values(RUNTIME_FEEDS);
  const seenVersions: { version: Gms2Version; label: string }[] = [];
  for (const { url: runtimeUrl, label } of feeds) {
    const allVersions = await listRuntimes(ctx, { igorPath, runtimeUrl });
    for (const v of allVersions) {
      seenVersions.push({ version: v, label });
    }
    const completeVersion = allVersions
      .filter((v) => gms2VersionSatisfies(v, version))
      .sort((a, b) => gms2VersionCompare(b, a))[0];
    if (completeVersion) {
      return { runtimeUrl, completeVersion };
    }
  }

  const fullList = seenVersions
    .map(({ version: v, label }) => `${gms2VersionToString(v)} (${label})`)
    .join("\n");
  throw new KnownError(
    `No runtime version '${gms2VersionToString(version)}' found. Available options:\n${fullList}`,
  );
}

export async function installRuntimeIfNeeded(
  ctx: Context,
  log: Log,
  {
    licenseFile,
    igorPath,
    cache,
    target,
    version,
    runtimeFeed,
  }: {
    licenseFile: string;
    igorPath: string;
    cache: Cache;
    target: Target;
    version?: Gms2VersionPartial;
    runtimeFeed?: string;
  },
): Promise<string> {
  // A custom feed can reuse YoYo's version numbers, so its runtimes are cached
  // apart from the official ones.
  const runtimeDirName = runtimeFeed
    ? `runtimes-gms2-${createHash("sha256").update(runtimeFeed).digest("hex").slice(0, 12)}`
    : "runtimes-gms2";
  const runtimeDir = await cache.getSubDirPath(ctx, runtimeDirName, {
    preferShared: true,
  });
  let runtimeLocation = await findRuntimeLocation(ctx, runtimeDir, version);

  // FIXME: if this fails, we should delete the runtime dir and try again
  const installedModules = runtimeLocation
    ? await getInstalledRuntimeModules(ctx, runtimeLocation)
    : [];

  if (runtimeLocation && installedModules.includes(target)) {
    log.success("Runtime found");
    return runtimeLocation;
  }

  // If a runtime is already cached but just missing this module, install the
  // module for that exact cached version. Otherwise we could resolve to a
  // different "latest" version (e.g. from a different feed) and install the
  // module there instead, leaving the runtime we actually picked still
  // missing it.
  const installVersion: Gms2VersionPartial | undefined = runtimeLocation
    ? parseRuntimeVersionFromDirName(ctx.path.basename(runtimeLocation))
    : version;

  // Looks like we need to actually download the runtime!
  const { runtimeUrl, completeVersion } = await resolveRuntimeFeed(ctx, {
    igorPath,
    version: installVersion,
    runtimeFeed,
  });

  // Install into a temporary directory first, then merge into the real
  // runtime dir. This avoids overwriting modules that were already installed
  // by a previous call.
  const tempDir = await ctx.fs.mkdtemp(
    ctx.path.join(ctx.os.tmpdir(), "gm-runtime-"),
  );

  try {
    await installRuntime(ctx, log, {
      igorPath,
      runtimeDir: tempDir,
      modules: [target],
      licenseFile,
      version: completeVersion,
      runtimeUrl,
    });

    const tempRuntimeLocation = await findRuntimeLocation(ctx, tempDir);
    if (!tempRuntimeLocation) {
      throw new Error(
        "Invariant broken: no runtime found in temp directory after installation",
      );
    }
    const runtimeName = ctx.path.basename(tempRuntimeLocation);
    const destLocation = ctx.path.join(runtimeDir, runtimeName);

    // Read the existing receipt before copying so we can merge it
    const receiptPath = ctx.path.join(destLocation, "receipt.json");
    let existingReceipt: Record<string, unknown> = {};
    try {
      existingReceipt = receiptSchema.parse(
        JSON.parse(await ctx.fs.readFile(receiptPath, "utf-8")),
      );
    } catch {
      // No existing receipt
    }

    await ctx.fs.mkdir(destLocation, { recursive: true });
    await ctx.fs.cp(tempRuntimeLocation, destLocation, { recursive: true });

    // Merge the old receipt entries into the new one so previously
    // installed modules are not forgotten.
    const newRaw = await ctx.fs.readFile(receiptPath, "utf-8");
    const mergedReceipt = {
      ...existingReceipt,
      ...receiptSchema.parse(JSON.parse(newRaw)),
    };
    await ctx.fs.writeFile(receiptPath, JSON.stringify(mergedReceipt, null, 2));
  } catch (e) {
    log.error("Failed to install runtime");
    throw new KnownError(e);
  } finally {
    await ctx.fs.rm(tempDir, { recursive: true, force: true });
  }
  log.success("Runtime installed");

  // Keep honouring the requested version: without it we'd hand back whatever
  // runtime in the cache happens to be newest, which is rarely the one we just
  // installed.
  runtimeLocation = await findRuntimeLocation(ctx, runtimeDir, version);
  if (!runtimeLocation) {
    throw new Error("Invariant broken: no runtime found after installation");
  }
  await installationFixup(ctx, runtimeLocation);
  return runtimeLocation;
}

export async function getInstalledRuntimeModules(
  ctx: Context,
  runtimeLocation: string,
): Promise<Module[]> {
  const receiptPath = ctx.path.join(runtimeLocation, "receipt.json");
  const content = await ctx.fs.readFile(receiptPath, "utf-8");
  const receipt = z.record(z.string(), z.unknown()).parse(JSON.parse(content));

  return Object.keys(receipt)
    .map((key) => ModuleSchema.safeParse(key))
    .filter((result) => result.success)
    .map((result) => result.data);
}

const MIN_RUNTIME_WITH_USABLE_IGOR: Gms2Version = [2026, 0, 0, 0];

/**
 * Every runtime ships the Igor that was built alongside it, at
 * `bin/igor/<platform>/<arch>/Igor`. That copy is the one that agrees with the
 * runner about where files belong on disk, so it's what we build with.
 *
 * The standalone Igor we download to bootstrap (fetch a license, list and
 * install runtimes) is versioned separately from the runtimes and lags behind
 * them, which silently breaks targets where Igor does the packaging. For
 * example on OperaGX, external assets such as `.yytex` texture pages moved into
 * an `assets` subfolder of the package, and a runner from a runtime newer than
 * the bootstrap Igor 404s on every one of them.
 * See https://github.com/YoYoGames/GameMaker-Bugs/issues/15930
 *
 * Returns undefined when the runtime has no usable Igor, in which case the
 * caller should stick with the bootstrap one.
 */
export async function findRuntimeIgor(
  ctx: Context,
  runtimeLocation: string,
): Promise<string | undefined> {
  const runtimeVersion = parseRuntimeVersionFromDirName(
    ctx.path.basename(runtimeLocation),
  );
  // Older runtimes predate the Igor flags we build with (-projectool, -prefabs,
  // -jsonErrors), so for those the bootstrap Igor really is the better choice.
  if (
    runtimeVersion === undefined ||
    gms2VersionCompare(runtimeVersion, MIN_RUNTIME_WITH_USABLE_IGOR) < 0
  ) {
    return undefined;
  }

  const platform = ctx.process.platform;
  const platformDir = IGOR_PLATFORM_DIRS[platform] ?? platform;
  // We use x64 builds on ARM Windows, and fall back to the x64 build under
  // Rosetta on Apple Silicon, matching downloadIgor().
  const archDirs =
    platform === "win32"
      ? ["x64"]
      : platform === "darwin"
        ? [ctx.process.arch, "x64"]
        : [ctx.process.arch];

  for (const archDir of archDirs) {
    const igorPath = ctx.path.join(
      runtimeLocation,
      "bin",
      "igor",
      platformDir,
      archDir,
      platform === "win32" ? "Igor.exe" : "Igor",
    );
    if (!(await exists(ctx, igorPath))) {
      continue;
    }
    if (platform !== "win32") {
      // installationFixup() already does this for runtimes we installed
      // ourselves, but be safe about runtimes left behind by other tools.
      try {
        await ctx.fs.chmod(igorPath, 0o755);
      } catch {
        // Read-only cache, or someone else owns the file: if it's already
        // executable the spawn below still works, and if it isn't we'd rather
        // report the spawn failure than this one.
      }
    }
    return igorPath;
  }

  return undefined;
}
