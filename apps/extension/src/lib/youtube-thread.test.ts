import { describe, expect, it } from "vitest";
import { authorId, toThreadMessages, type CommentRef } from "./youtube";

function ref(id: string, threadId: string, isReply: boolean): CommentRef {
  return { id, textEl: {} as HTMLElement, text: id, author: `@${id}`, threadId, isReply };
}

describe("thread messages", () => {
  it("hashes authors and replies to the top comment", async () => {
    const msgs = await toThreadMessages([ref("t1", "T1", false), ref("r1", "T1", true)]);
    expect(msgs[0]).toMatchObject({ id: "t1", text: "t1", reply_to: null });
    expect(msgs[1]).toMatchObject({ id: "r1", reply_to: "t1" });
    expect(msgs[0].author_id).toMatch(/^[0-9a-f]{16}$/);
    expect(msgs[0].author_id).toBe(await authorId("@t1"));
    expect(msgs[0].author_id).not.toBe(msgs[1].author_id);
  });
});
