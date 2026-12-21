// Edits must never be lost or overwritten. Needs the frontend running at APP_URL.
// Every request that leaves the app is faked in the browser, so real notes are never touched.
import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { chromium } from "playwright-core";

const APP = process.env.APP_URL ?? "http://localhost:3000";
let browser, page, note, patches, intercept;

const reply = (status, body) => ({ status, headers: { "access-control-allow-origin": "*" }, contentType: "application/json", body: JSON.stringify(body) });
const line = index => page.locator(".panel textarea").nth(index);
const title = () => page.locator(".panel-head input").first();
const notSaved = () => page.getByText(/not saved/i);
const settle = () => page.waitForTimeout(300);
const openNote = async () => { await page.locator(".sticky-card").click(); await line(0).waitFor(); };
const closeNote = async () => { await page.locator(".panel-head button").click(); await page.locator(".panel").waitFor({ state: "detached" }); };
const until = async (check, what) => { for (let i = 0; i < 100; i++) { if (await check()) return; await page.waitForTimeout(50); } assert.fail(`timed out waiting for ${what}`); };

async function fakeApi(route) {
  const request = route.request(), path = new URL(request.url()).pathname;
  if (request.method() === "GET") return path.endsWith("/notes") ? route.fulfill(reply(200, [note])) : route.abort();
  const [kind, id] = path.split("/").slice(-2), change = request.postDataJSON();
  patches.push(change);
  const failure = await intercept?.(change);
  if (failure) return failure === "offline" ? route.abort() : route.fulfill(failure);
  Object.assign(kind === "blocks" ? note.blocks.find(block => block.id === Number(id)) : note, change);
  return route.fulfill(reply(200, { ok: true }));
}

before(async () => { browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? "chrome" }); });
after(() => browser?.close());
beforeEach(async () => {
  note = { id: 1, title: "Synthetic note", scan_date: "2026-12-21", subject: "", topic: "", image_path: "x.png", canvas_x: 80, canvas_y: 80, blocks: [{ id: 1, content: "raw ocr one" }, { id: 2, content: "raw ocr two" }] };
  patches = []; intercept = null;
  await page?.close();
  page = await browser.newPage();
  page.setDefaultTimeout(8000);
  await page.route(url => url.origin !== new URL(APP).origin, fakeApi);
  await page.goto(APP);
  await openNote();
});

test("a correction survives close, reopen, an idle focus and blur, and reload", async () => {
  await line(0).fill("corrected line");
  await line(0).blur();
  await until(() => patches.length === 1, "the save");
  await closeNote();
  await openNote();
  assert.equal(await line(0).inputValue(), "corrected line");

  await line(0).focus();
  await line(0).blur();
  await settle();
  assert.deepEqual(patches, [{ content: "corrected line" }], "an idle focus and blur must not send anything");

  await page.reload();
  await openNote();
  assert.equal(await line(0).inputValue(), "corrected line");
});

test("Escape while typing still saves", async () => {
  await line(0).fill("typed then escape");
  await page.keyboard.press("Escape");
  await until(() => note.blocks[0].content === "typed then escape", "the save");
});

for (const [name, failure, reason] of [
  ["a server error", reply(500, { error: "Database is locked." }), /Database is locked/],
  ["a crash page", { ...reply(500, ""), contentType: "text/html", body: "<h1>Internal Server Error</h1>" }, /500/],
  ["an unreachable API", "offline", /did not respond/],
]) test(`${name} keeps the draft and can be retried`, async () => {
  intercept = () => failure;
  await line(0).fill("my draft");
  await title().fill("My title");
  await title().blur();
  await until(async () => /^2 edits/.test(await notSaved().textContent()), "both failures to show");
  assert.match(await notSaved().textContent(), reason);

  await closeNote();
  assert.ok(await notSaved().isVisible(), "the error must stay visible after closing the note");
  await openNote();
  assert.equal(await line(0).inputValue(), "my draft");
  assert.equal(await title().inputValue(), "My title");

  const [dialog] = await Promise.all([page.waitForEvent("dialog"), page.evaluate(() => void setTimeout(() => location.reload()))]);
  assert.equal(dialog.type(), "beforeunload");
  await dialog.dismiss();

  intercept = null;
  await page.getByRole("button", { name: "Retry" }).click();
  await notSaved().waitFor({ state: "detached" });
  assert.equal(note.blocks[0].content, "my draft");
  assert.equal(note.title, "My title");
});

for (const [name, input, stored] of [["line", () => line(0), () => note.blocks[0].content], ["title", title, () => note.title]])
  test(`a slow ${name} save never replaces newer text`, async () => {
    let release;
    const held = new Promise(resolve => { release = resolve; });
    intercept = change => Object.values(change)[0] === "first" ? held : undefined;
    await input().fill("first");
    await input().blur();
    await until(() => patches.length === 1, "the first save to start");
    await closeNote();
    await openNote();
    assert.equal(await input().inputValue(), "first", "the draft must stay visible while its save is pending");

    await input().fill("second");
    await input().blur();
    await settle();
    assert.equal(patches.length, 1, "the newer save must wait for the older one");
    await input().fill("third");
    release();
    await until(() => stored() === "second", "the second save");
    await settle();
    assert.equal(await input().inputValue(), "third", "finished saves must not replace text still being typed");
    await input().blur();
    await until(() => stored() === "third", "the last save");
    assert.deepEqual(patches.map(change => Object.values(change)[0]), ["first", "second", "third"]);
  });
