// A missing line can be added by hand, once, in the right place, without losing what was typed.
// Needs the frontend at APP_URL. Every request that leaves the app is faked, so real notes are never touched.
import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { chromium } from "playwright-core";

const APP = process.env.APP_URL ?? "http://localhost:3000";
const headers = { "access-control-allow-origin": "*", "access-control-allow-methods": "*", "access-control-allow-headers": "*" };
const HTML = `    <li class="a">Tom &amp; "Jerry" \u2014 5 < 6, it's  OK</li>  \n    </ul> `;
let browser, page, note, sent, intercept;

const line = index => page.locator(".panel textarea").nth(index);
const lines = () => page.locator(".panel textarea").evaluateAll(items => items.map(item => item.value));
const stored = () => note.blocks.map(block => block.content);
const addBefore = number => page.getByRole("button", { name: `Add missing line before line ${number}` }).click();
const addAtEnd = () => page.getByRole("button", { name: "Add missing line at the end" }).click();
const notSaved = () => page.getByText(/not saved\. /);
const settle = () => page.waitForTimeout(300);
const openNote = async () => { await page.locator(".sticky-card").click(); await page.locator(".panel-blocks").waitFor(); };
const closeNote = async () => { await page.locator(".panel-head button").click(); await page.locator(".panel").waitFor({ state: "detached" }); };
const until = async (check, what) => { for (let i = 0; i < 100; i++) { if (await check()) return; await page.waitForTimeout(50); } assert.fail(`timed out waiting for ${what}`); };
const saves = count => until(() => sent.length === count, `${count} requests, got ${JSON.stringify(sent)}`);

async function fakeApi(route) {
  const request = route.request(), path = new URL(request.url()).pathname, method = request.method();
  if (method === "GET") return path.endsWith("/notes") ? route.fulfill({ headers, json: [note] }) : route.abort();
  const body = request.postDataJSON(), id = Number(path.split("/").pop());
  sent.push({ method, id, ...body });
  const failure = await intercept?.({ method, ...body });
  if (failure === 500) return route.fulfill({ status: 500, headers, json: { error: "Database is locked." } });
  const existing = note.blocks.find(block => block.id === id);
  if (existing) existing.content = body.content;
  else {
    assert.equal(method, "PUT", "an unknown line can only be created");
    const index = body.before === null ? note.blocks.length : note.blocks.findIndex(block => block.id === body.before);
    assert.notEqual(index, -1, "a line can only be placed before a line the API knows");
    note.blocks.splice(index, 0, { id, content: body.content });
  }
  return failure === "lost reply" ? route.abort() : route.fulfill({ headers, json: note });
}

async function open(contents, source) {
  note = { id: 1, title: "Synthetic note", scan_date: "2026-12-21", subject: "", topic: "", image_path: "scan-1.png", canvas_x: 80, canvas_y: 80, blocks: contents.map((content, index) => ({ id: 10 + index, content })), ...(source && { source }) };
  sent = []; intercept = null;
  await page?.close();
  page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  page.setDefaultTimeout(8000);
  await page.route(url => url.origin !== new URL(APP).origin, fakeApi);
  await page.goto(APP);
  await openNote();
}

before(async () => { browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? "chrome" }); });
after(() => browser?.close());
beforeEach(() => open(["one", "two", "three"]));

test("the first line of a note without text, with HTML kept exactly", async () => {
  await open([], { page_number: 1, page_count: 1, failed_pages: [], blank_pages: [] });
  await page.locator(".review-bar").getByText("No text found").waitFor();
  await addAtEnd();
  await page.keyboard.insertText(HTML);
  await page.locator(".review-bar").getByText("No text found").waitFor(); // still true until it is saved
  await line(0).blur();
  await saves(1);
  await page.locator(".review-bar").waitFor({ state: "detached" });
  assert.deepEqual(stored(), [HTML]);
  await page.reload();
  assert.equal(await page.locator(".sticky-card li").count(), 0, "typed HTML must be shown as text");
  await openNote();
  assert.deepEqual(await lines(), [HTML]);

  await line(0).fill(HTML + "!");
  await line(0).blur();
  await saves(2);
  await closeNote();
  await openNote();
  assert.deepEqual(await lines(), [HTML + "!"], "editing must keep the indentation too");
});

test("lines go before, between and after, and stay there after a reload", async () => {
  for (const [add, text] of [[() => addBefore(1), "zero"], [() => addBefore(3), "one and a half"], [addAtEnd, "four"]]) {
    await add();
    await page.keyboard.insertText(text);
    const [scan, box] = [await page.locator(".panel-scan").boundingBox(), await page.locator(".panel textarea:focus").boundingBox()];
    assert.ok(scan.x + scan.width <= box.x && scan.y < 800 && box.y >= 0 && box.y + box.height <= 800, "the scan must stay beside the new line");
    await page.locator(".panel textarea:focus").blur();
    await until(() => stored().includes(text), `"${text}" to be saved`);
  }
  const expected = ["zero", "one", "one and a half", "two", "three", "four"];
  assert.deepEqual(await lines(), expected);
  assert.deepEqual(stored(), expected);
  assert.deepEqual(note.blocks.filter(block => block.id < 20).map(block => [block.id, block.content]), [[10, "one"], [11, "two"], [12, "three"]]);
  assert.equal(new Set(note.blocks.map(block => block.id)).size, 6);
  assert.ok(note.blocks.every(block => Number.isSafeInteger(block.id) && block.id > 0));
  await page.reload();
  await openNote();
  assert.deepEqual(await lines(), expected);
});

test("a failed save keeps the draft, and retrying adds one line", async () => {
  intercept = () => 500;
  await addBefore(2);
  await page.keyboard.insertText("missing");
  await line(1).blur();
  await page.getByText("1 edit not saved. Database is locked.").waitFor();
  assert.deepEqual(await lines(), ["one", "missing", "two", "three"]);
  await closeNote();
  assert.ok(await notSaved().isVisible());
  await openNote();
  assert.deepEqual(await lines(), ["one", "missing", "two", "three"], "the draft must still be in its place");

  intercept = null;
  await page.getByRole("button", { name: "Retry" }).click();
  await notSaved().waitFor({ state: "detached" });
  assert.deepEqual(stored(), ["one", "missing", "two", "three"]);
});

test("a lost reply does not lead to a second line, even if the text changed", async () => {
  intercept = () => "lost reply";
  await addBefore(2);
  await page.keyboard.insertText("missing");
  await line(1).blur();
  await page.getByText("The local API did not respond").waitFor();
  assert.deepEqual(stored(), ["one", "missing", "two", "three"], "the API did save it");
  intercept = null;
  await line(1).fill("missing, corrected");
  await line(1).blur();
  await until(() => stored()[1] === "missing, corrected", "the retry");
  await notSaved().waitFor({ state: "detached" });
  assert.deepEqual(stored(), ["one", "missing, corrected", "two", "three"]);
  assert.equal(new Set(sent.map(request => request.id)).size, 1);
  await page.reload();
  await openNote();
  assert.deepEqual(await lines(), ["one", "missing, corrected", "two", "three"]);
});

test("one save sends one request, and typing during it is kept", async () => {
  let release;
  const held = new Promise(resolve => { release = resolve; });
  intercept = ({ method }) => method === "PUT" ? held : undefined;
  await addAtEnd();
  await page.keyboard.insertText("first");
  await line(3).blur();
  await saves(1);
  await line(3).focus();
  await line(3).blur();
  await settle();
  assert.equal(sent.length, 1, "leaving the field again must not send it again");

  await line(3).focus();
  await page.keyboard.press("End");
  await page.keyboard.insertText(" and more");
  release();
  await until(() => stored().length === 4, "the line to be created");
  await settle();
  assert.equal(await line(3).inputValue(), "first and more");
  assert.ok(await line(3).evaluate(item => item === document.activeElement), "saving must not take the cursor away");
  await line(3).blur();
  await until(() => stored()[3] === "first and more", "the rest");
  assert.deepEqual(sent.map(request => [request.method, request.content]), [["PUT", "first"], ["PATCH", "first and more"]]);
  await line(3).focus();
  await line(3).blur();
  await settle();
  assert.equal(sent.length, 2);
});

test("two lines in the same place keep their order when saved late", async () => {
  for (const secondWorks of [true, false]) {
    await open(["one", "two"]);
    intercept = ({ content }) => content === "a" || !secondWorks ? 500 : undefined;
    await addBefore(2);
    await page.keyboard.insertText("a");
    await line(1).blur();
    await notSaved().waitFor();
    await addBefore(3);
    await page.keyboard.insertText("b");
    await line(2).blur();
    await saves(2);
    await settle();
    intercept = null;
    await page.getByRole("button", { name: "Retry" }).click();
    await until(() => stored().length === 4, "both lines");
    assert.deepEqual(stored(), ["one", "a", "b", "two"]);
    assert.deepEqual(await lines(), ["one", "a", "b", "two"]);
  }
});

test("empty and discarded lines are never sent", async () => {
  await addBefore(1);
  await closeNote();
  await openNote();
  assert.deepEqual(await lines(), ["one", "two", "three"]);
  await addBefore(1);
  await page.keyboard.insertText("   ");
  await line(0).blur();
  await addBefore(3);
  await page.keyboard.insertText("changed my mind");
  await page.getByRole("button", { name: "Discard line 3" }).click();
  await closeNote();
  await openNote();
  assert.deepEqual(await lines(), ["one", "two", "three"]);
  await settle();
  assert.deepEqual(sent, []);
});

test("flags stay on their lines, and a saved new line can be flagged", async () => {
  await page.getByRole("button", { name: "Flag as wrong, line 2" }).click();
  await addBefore(1);
  await page.keyboard.insertText("zero");
  assert.equal(await page.getByRole("button", { name: "Flag as wrong, line 1" }).count(), 0, "an unsaved line cannot be flagged");
  await line(0).blur();
  await saves(1);
  await page.getByRole("button", { name: "Remove flag, line 3" }).waitFor();
  await page.getByRole("button", { name: "Flag as wrong, line 1" }).click();
  const [[, flags]] = await page.evaluate(() => Object.entries(localStorage));
  assert.deepEqual(JSON.parse(flags), ["scan-1.png/11", `scan-1.png/${note.blocks[0].id}`]);
  await page.reload();
  await openNote();
  await page.getByRole("button", { name: "Remove flag, line 1" }).waitFor();
  await page.getByRole("button", { name: "Remove flag, line 3" }).waitFor();
});
