import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import fixture from "../test/report.fixture.json";
import { App } from "./App";

function serve(body: unknown, ok = true) {
  vi.stubGlobal(
    "fetch",
    vi.fn(() => Promise.resolve({ ok, status: ok ? 200 : 404, json: () => Promise.resolve(body) })),
  );
}

afterEach(() => vi.unstubAllGlobals());

test("leads with the speed-up and unchanged transcripts", async () => {
  serve(fixture);
  render(<App />);
  expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(/faster decoding/);
  expect(screen.getByRole("list", { name: "Gates" })).toBeInTheDocument();
});

test("shows how an utterance was decoded", async () => {
  serve(fixture);
  render(<App />);
  await screen.findByRole("heading", { level: 1 });
  await userEvent.click(screen.getByRole("button", { name: "Utterance 2" }));
  expect(screen.getByLabelText(/Model transcript/)).toBeInTheDocument();
});

test("lists every decoder", async () => {
  serve(fixture);
  render(<App />);
  await screen.findByRole("heading", { level: 1 });
  expect(screen.getByRole("table", { name: /Every decoder/ })).toBeInTheDocument();
});

test("a missing report offers a retry", async () => {
  serve({}, false);
  render(<App />);
  expect(await screen.findByRole("alert")).toHaveTextContent("adl report");
});
