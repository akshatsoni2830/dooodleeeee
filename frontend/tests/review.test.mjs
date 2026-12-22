// The review view lists known problems and the user's own flags, and never costs an edit. Needs the frontend at APP_URL.
// Every request that leaves the app is faked in the browser, so real notes are never touched.
import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { chromium } from "playwright-core";

const APP = process.env.APP_URL ?? "http://localhost:3000";
const headers = { "access-control-allow-origin": "*" };
const scan = `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="1100"><rect width="800" height="1100" fill="#fff"/><path d="M60 100h600M60 200h500" stroke="#000" stroke-width="8"/></svg>`;
let browser, page, notes, patches, failure;

const note = (id, title, lines, source) => ({ id, title, scan_date: "2026-12-21", subject: "", topic: "", image_path: `scan-${id}.png`, canvas_x: 80, canvas_y: 80, blocks: lines.map((content, index) => ({ id: id * 10 + index, content })), ...(source && { source }) });
const source = (page_number, page_count, failed = [], blank_pages = []) => ({ page_number, page_count, failed_pages: failed.map(number => ({ page_number: number, error: "The page is damaged." })), blank_pages });
const tab = () => page.getByRole("button", { name: /^Needs review/ });
const card = title => page.locator(".sticky-card").filter({ hasText: title });
const cards = () => page.locator(".sticky-card h5").allTextContents();
const line = index => page.locator(".panel textarea").nth(index);
const flag = number => page.getByRole("button", { name: `Flag as wrong, line ${number}` });
const unflag = number => page.getByRole("button", { name: `Remove flag, line ${number}` });
const closeNote = async () => { await page.locator(".panel-head button").click(); await page.locator(".panel").waitFor({ state: "detached" }); };
const until = async (check, what) => { for (let i = 0; i < 100; i++) { if (await check()) return; await page.waitForTimeout(50); } assert.fail(`timed out waiting for ${what}`); };
const count = async expected => until(async () => (await tab().textContent()).endsWith(String(expected)), `the review count to be ${expected}, it is "${await tab().textContent()}"`);

async function open(size = { width: 1280, height: 800 }) {
  await page?.context().close();
  page = await (await browser.newContext({ viewport: size })).newPage();
  page.setDefaultTimeout(8000);
  await page.route(url => url.origin !== new URL(APP).origin, async route => {
    const request = route.request(), path = new URL(request.url()).pathname;
    if (request.method() === "GET") return path.endsWith("/notes") ? route.fulfill({ headers, json: notes }) : path.includes("/uploads/") ? route.fulfill({ contentType: "image/svg+xml", body: scan }) : route.abort();
    const change = request.postDataJSON(), id = Number(path.split("/").pop());
    patches.push({ path, ...change });
    if (failure) return route.fulfill({ status: 500, headers, json: { error: failure } });
    Object.assign(path.includes("/blocks/") ? notes.flatMap(item => item.blocks).find(block => block.id === id) : notes.find(item => item.id === id), change);
    return route.fulfill({ headers, json: { ok: true } });
  });
  await page.goto(APP);
  await page.locator(".sticky-card").first().waitFor();
}

before(async () => { browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? "chrome" }); });
after(() => browser?.close());
beforeEach(async () => {
  notes = [note(1, "First", ["first line", "second line"], source(1, 1)), note(2, "Second", ["another line"])];
  patches = []; failure = "";
  await open();
});

test("only known problems are listed, each once, and ordinary notes are not", async () => {
  notes = [
    note(1, "Ordinary photo", ["text"], source(1, 1)), note(2, "Older note", ["text"]),
    note(3, "Blank page", [], source(1, 2, [], [1])), note(4, "After the blank", ["text"], source(2, 2, [], [1])),
    note(5, "Unread page", [], source(1, 1)), note(6, "Older unread", []),
    note(7, "Before the gap", ["text"], source(1, 5, [2, 3])), note(8, "After the gap", ["text"], source(4, 5, [2, 3])), note(9, "Last page", ["text"], source(5, 5, [2, 3])),
    note(10, "First page lost", ["text"], source(2, 3, [1])), note(11, "Fine page", ["text"], source(3, 3, [1])),
  ];
  await open();
  await count(5);
  assert.equal(await card("Ordinary photo").locator(".review-reason").count(), 0);
  await tab().click();
  assert.deepEqual((await cards()).sort(), ["Before the gap", "Blank page", "First page lost", "Older unread", "Unread page"]);
  for (const [title, reason] of [["Blank page", "Possibly blank page"], ["Unread page", "No text found"], ["Older unread", "No text found"], ["Before the gap", "Pages 2, 3 not imported"], ["First page lost", "Page 1 not imported"]])
    assert.deepEqual(await card(title).locator(".review-reason").allTextContents(), [reason]);
  await page.getByText("does not check whether the rest of the text is correct").waitFor();
  await page.getByRole("button", { name: "Grid" }).click();
  assert.equal((await cards()).length, 11);
});

test("an empty review list does not claim the text is correct", async () => {
  await count(0);
  await tab().click();
  await page.getByText("That does not mean every line was read correctly").waitFor();
  assert.deepEqual(await cards(), []);
});

test("a flag is local, labelled, survives a reload and never touches the note", async () => {
  await card("First").click();
  await page.locator(".panel").getByText("saved only in this browser").waitFor();
  await flag(2).click();
  await unflag(2).waitFor();
  await closeNote();
  await count(1);
  await page.reload();
  await count(1);
  await tab().click();
  assert.deepEqual(await cards(), ["First"]);
  assert.deepEqual(await card("First").locator(".review-reason").allTextContents(), ["1 line flagged by you"]);
  const stored = await page.evaluate(() => Object.entries(localStorage));
  assert.deepEqual(stored, [["doooodle:review-flags:" + (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:5000"), JSON.stringify(["scan-1.png/11"])]]);

  await card("First").click();
  await unflag(2).click();
  await flag(2).waitFor();
  await closeNote();
  await count(0);
  assert.deepEqual(patches, [], "flags must never reach the API");
  assert.deepEqual(notes[0].blocks.map(block => block.content), ["first line", "second line"]);
});

test("a flag never moves to a different scan that reuses the same ids", async () => {
  await card("First").click();
  await flag(1).click();
  await closeNote();
  await count(1);
  notes = [{ ...notes[0], image_path: "scan-from-a-new-database.png" }];
  await page.reload();
  await count(0);
});

test("two open tabs keep each other's flags", async () => {
  const other = await page.context().newPage();
  await other.route(url => url.origin !== new URL(APP).origin, route => new URL(route.request().url()).pathname.endsWith("/notes") ? route.fulfill({ headers, json: notes }) : route.abort());
  await other.goto(APP);
  await other.locator(".sticky-card").filter({ hasText: "Second" }).click();
  await other.getByRole("button", { name: "Flag as wrong, line 1" }).click();
  await count(1);
  await card("First").click();
  await flag(1).click();
  await count(2);
  await page.reload();
  await count(2);
  await other.close();
});

test("flags still work, and say so, when the browser refuses to store them", async () => {
  await page.evaluate(() => { Storage.prototype.setItem = () => { throw new Error("full"); }; });
  await card("First").click();
  await flag(1).click();
  await flag(2).click();
  await page.locator(".panel").getByText("not storing flags").waitFor();
  await closeNote();
  await count(1);
  assert.deepEqual(await card("First").locator(".review-reason").allTextContents(), ["2 lines flagged by you"]);
});

test("reviewing keeps edits: moving on saves, and a failed save keeps the draft", async () => {
  await card("Second").click();
  await flag(1).click();
  await closeNote();
  await card("First").click();
  await flag(1).click();
  await closeNote();
  await tab().click();
  await card("First").click();
  await line(0).fill("corrected while reviewing");
  await page.getByRole("button", { name: "Next to review" }).click();
  await until(async () => await line(0).inputValue() === "another line", "the next note");
  await until(() => notes[0].blocks[0].content === "corrected while reviewing", "the save");
  assert.equal(patches.length, 1);

  failure = "Database is locked.";
  await line(0).fill("draft that cannot be saved");
  await unflag(1).click();
  await page.getByText(/1 edit not saved. Database is locked/).waitFor();
  assert.equal(await line(0).inputValue(), "draft that cannot be saved", "changing a flag must not touch the draft");
  await page.getByRole("button", { name: "Next to review" }).click();
  await until(async () => await line(0).inputValue() === "corrected while reviewing", "the other note");
  failure = "";
  await page.getByRole("button", { name: "Retry" }).click();
  await until(() => notes[1].blocks[0].content === "draft that cannot be saved", "the retried save");
});

test("the scan stays beside the text being edited, and above it on a phone", async () => {
  notes = [note(1, "Long page", Array.from({ length: 30 }, (_, index) => `line ${index + 1}`), source(1, 1))];
  for (const [size, beside] of [[{ width: 1280, height: 800 }, true], [{ width: 800, height: 700 }, true], [{ width: 390, height: 800 }, false]]) {
    await open(size);
    await card("Long page").click();
    await line(29).scrollIntoViewIfNeeded();
    await line(29).focus();
    await page.waitForTimeout(500);
    const [image, text] = [await page.locator(".panel-scan").boundingBox(), await line(29).boundingBox()];
    assert.ok(image.height > 200 && image.y >= 0 && image.y + 200 < size.height, `the scan must still be visible at ${size.width}px`);
    assert.ok(text.y + text.height <= size.height + 1, "the text must be visible too");
    assert.ok(beside ? image.x + image.width <= text.x : image.y + image.height <= text.y + 1, `wrong layout at ${size.width}px`);
  }
  assert.match(await page.getByRole("link", { name: "Open the scan preview full size" }).getAttribute("href"), /\/uploads\/scan-1\.png$/);
});
