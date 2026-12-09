import { describe, expect, it } from "vitest";
import { vhValue } from "./viewport";

describe("vhValue", () => {
  it("is a hundredth of the full-window probe's height", () => {
    // Safari at 80% zoom in a 900 px window: the probe is 1125 page pixels tall
    expect(vhValue(1125)).toBe("11.25px");
    expect(vhValue(812)).toBe("8.12px");
  });

  it("leaves the stylesheet's value alone when the probe isn't laid out", () => {
    expect(vhValue(0)).toBeNull();
  });
});
