// Failed pages must be visible after an upload. Needs the frontend running at APP_URL.
// Every request that leaves the app is faked in the browser, so real notes are never touched.
import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { chromium } from "playwright-core";

const APP = process.env.APP_URL ?? "http://localhost:3000";
const headers = { "access-control-allow-origin": "*" };
let browser, page, notes, answer;

const note = (id, source) => ({ id, title: `Synthetic ${id}`, scan_date: "2026-12-21", subject: "", topic: "", image_path: "x.png", canvas_x: 80, canvas_y: 80, blocks: [{ id, content: "line" }], ...(source && { source }) });
const status = () => page.locator("main > [role=status]");
const says = text => status().filter({ hasText: text }).waitFor();
const upload = () => page.locator("input[type=file]").setInputFiles({ name: "pages.pdf", mimeType: "application/pdf", buffer: Buffer.from("synthetic") });
const canUploadAgain = async () => { assert.equal(await page.locator("input[type=file]").isEnabled(), true); assert.equal(await page.locator("input[type=file]").inputValue(), "", "the same file must be selectable again"); };

before(async () => { browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL ?? "chrome" }); });
after(() => browser?.close());
beforeEach(async () => {
  notes = [];
  await page?.close();
  page = await browser.newPage();
  page.setDefaultTimeout(8000);
  await page.route(url => url.origin !== new URL(APP).origin, route => {
    if (route.request().method() === "POST") return answer(route);
    return new URL(route.request().url()).pathname.endsWith("/notes") ? route.fulfill({ headers, json: notes }) : route.abort();
  });
  await page.goto(APP);
});

const imported = created => route => { notes = created; return route.fulfill({ status: 201, headers, json: created }); };

test("a partial PDF names the failed page, in both views and after a reload", async () => {
  const source = page_number => ({ page_number, page_count: 3, failed_pages: [{ page_number: 2, error: "The page is damaged." }], blank_pages: [] });
  answer = imported([note(1, source(1)), note(2, source(3))]);
  await page.getByRole("button", { name: "Canvas" }).click();
  await upload();
  await says("Converted 2 of 3 pages. Page 2 not imported: The page is damaged. The original file is kept.");
  await page.getByRole("button", { name: "Grid" }).click();
  await says("Page 2 not imported");
  await canUploadAgain();

  await page.reload();
  await page.locator(".sticky-card").last().click();
  await page.locator(".panel").getByText("This is page 3 of 3. Page 2 not imported: The page is damaged.").waitFor();
});

test("a blank page is kept and labelled, only where it matters", async () => {
  const source = page_number => ({ page_number, page_count: 3, failed_pages: [], blank_pages: [2] });
  answer = imported([1, 2, 3].map(id => note(id, source(id))));
  await upload();
  await says("Converted 3 pages to editable blocks. Page 2 imported but looks blank: empty, or damaged in the file. The original file is kept.");
  const mentions = page.locator(".panel").getByText("looks blank");
  for (const [index, expected] of [[1, 1], [2, 0]]) {
    await page.locator(".sticky-card").nth(index).click();
    await page.locator(".panel textarea").waitFor();
    assert.equal(await mentions.count(), expected);
    await page.locator(".panel-head button").click();
    await page.locator(".panel").waitFor({ state: "detached" });
  }
});

test("complete imports and answers from an older API show no warning", async () => {
  answer = imported([note(1), note(2, { page_number: 2, page_count: 2, failed_pages: [], blank_pages: [] })]);
  await upload();
  await says("Converted 2 pages to editable blocks.");
  await page.locator(".sticky-card").first().click();
  await page.locator(".panel textarea").waitFor();
  assert.equal(await page.getByText("not imported").count(), 0);
});

for (const [name, reply, text] of [
  ["a rejected file", { status: 400, headers, json: { error: "Nothing was imported. The page is damaged.", failed_pages: [{ page_number: 1, error: "The page is damaged." }] } }, "Nothing was imported. The page is damaged."],
  ["a crashed API", { status: 500, headers, contentType: "text/html", body: "<h1>Internal Server Error</h1>" }, "The upload did not finish."],
  ["an unreachable API", null, "The upload did not finish."],
]) test(`${name} is reported and leaves the upload button usable`, async () => {
  answer = route => reply ? route.fulfill(reply) : route.abort();
  await upload();
  await says(text);
  await canUploadAgain();
});
