// Code OCR is an explicit, experimental choice for one import. Needs the frontend at APP_URL; the API is faked.
import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { chromium } from "playwright-core";

const APP = process.env.APP_URL ?? "http://localhost:3000";
const headers = { "access-control-allow-origin": "*" };
let browser, page, notes, posts, answer;

const note = (id, lines, extra) => ({ id, title: `Synthetic ${id}`, scan_date: "2026-12-21", subject: "", topic: "", image_path: `${id}.png`, canvas_x: 80, canvas_y: 80, blocks: lines.map((content, index) => ({ id: id * 10 + index, content })), ...extra });
const choice = () => page.getByRole("combobox", { name: "What is on the page" });
const status = () => page.locator("main > [role=status]");
const says = text => status().filter({ hasText: text }).waitFor();
const upload = () => page.locator("input[type=file]").setInputFiles({ name: "page.png", mimeType: "image/png", buffer: Buffer.from("synthetic") });
const fields = body => [...body.matchAll(/form-data; name="([^"]+)"/g)].map(match => match[1]);

before(async () => { browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? "chrome" }); });
after(() => browser?.close());
beforeEach(async () => {
  notes = []; posts = [];
  await page?.close();
  page = await browser.newPage();
  page.setDefaultTimeout(8000);
  await page.route(url => url.origin !== new URL(APP).origin, route => {
    if (route.request().method() === "POST") { posts.push(route.request().postDataBuffer().toString("latin1")); return route.fulfill({ headers, ...answer }); }
    return new URL(route.request().url()).pathname.endsWith("/notes") ? route.fulfill({ headers, json: notes }) : route.abort();
  });
  await page.goto(APP);
});

test("handwriting is the default and its request is unchanged", async () => {
  assert.equal(await choice().inputValue(), "text");
  answer = { status: 201, json: [note(1, ["line"])] };
  await upload();
  await says("Converted to editable blocks.");
  assert.deepEqual(fields(posts[0]), ["scan"]);
  assert.equal(await page.getByText("experimental Code OCR").count(), 0);
});

test("handwriting that could not be read is reported, and does not hide the text that was", async () => {
  answer = { status: 201, json: [note(1, ["", "a real line", ""])] };
  await upload();
  await says("Converted to editable blocks. 2 lines could not be read and were left empty.");
  const card = page.locator(".sticky-card").filter({ hasText: "2 lines could not be read" });
  assert.equal(await card.locator("p").first().textContent(), "a real line");
});

test("Code is explicit, labelled, honest about unread lines, and lasts one import", async () => {
  assert.deepEqual(await choice().locator("option").allTextContents(), ["Handwriting", "Code (experimental)"]);
  await choice().selectOption("code");
  notes = [note(1, ['<a href = "x" >', "", "if (a<b"], { reader: "code" })];
  answer = { status: 201, json: notes };
  await upload();
  await says("Read with experimental Code OCR: check every line against the scan. 1 line could not be read and was left empty.");
  assert.deepEqual(fields(posts[0]), ["scan", "mode"]);
  assert.match(posts[0], /name="mode"\r\n\r\ncode\r\n/);
  assert.equal(await choice().inputValue(), "text", "the next import must not silently use Code");

  await page.reload();
  await page.locator(".sticky-card").filter({ hasText: "1 line could not be read" }).click();
  await page.locator(".panel textarea").first().waitFor();
  assert.deepEqual(await page.locator(".panel textarea").evaluateAll(items => items.map(item => item.value)), ['<a href = "x" >', "", "if (a<b"], "text is shown exactly, with the unread line in its place");
});

test("an API without Code reading is not mistaken for one", async () => {
  await choice().selectOption("code");
  answer = { status: 201, json: [note(1, ["line"])] };
  await upload();
  await says("This API has no Code reading, so the page was read as normal handwriting.");
});

test("an unavailable reader is reported and the choice is kept for another try", async () => {
  await choice().selectOption("code");
  answer = { status: 503, json: { error: "Nothing was imported. PaddleOCR is unavailable.", failed_pages: [] } };
  await upload();
  await says("PaddleOCR is unavailable.");
  assert.equal(await choice().inputValue(), "code");
});
