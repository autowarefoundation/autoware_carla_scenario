// The GitHub dialog: edit the scenarios of a scenario package's repository
// (src/github/), and commit the open one back to it.

import { useState } from "preact/hooks";
import { editUrl, type GitHubSource, pullRequestUrl, type RepoFile } from "../github/client";
import type { CommitMode } from "../github/package";
import {
  commitDraft,
  githubStore,
  loadRepo,
  openFromRepo,
  pullRequestDraft,
  setToken,
} from "../github/session";
import { FRAMEWORK_VERSION } from "../model/packageManifest";
import { app, exportYaml, toast } from "../state/app";
import { useSelector } from "../state/createStore";
import { Dialog } from "./Dialog";

const value = (e: Event) => (e.target as HTMLInputElement).value;

export function GitHubButton() {
  const source = useSelector(app, (s) => s.draft?.github);
  return (
    <button
      type="button"
      onClick={() => githubStore.set({ dialogOpen: true, error: null })}
      title={
        source
          ? `Commit this scenario to ${source.repo}, or open another`
          : "Edit the scenarios of a scenario package's GitHub repository"
      }
    >
      {source ? "Commit to GitHub" : "Open from GitHub"}
    </button>
  );
}

export function GitHubDialog() {
  const error = useSelector(githubStore, (s) => s.error);
  const busy = useSelector(githubStore, (s) => s.busy);
  const draft = useSelector(app, (s) => s.draft);
  return (
    <Dialog title="GitHub" onClose={() => githubStore.set({ dialogOpen: false })} wide>
      {draft?.github ? (
        // Anew after a commit to another branch: the next one goes there too.
        <Commit key={`${draft.id}@${draft.github.ref}`} source={draft.github} />
      ) : null}
      <OpenRepo />
      <TokenField />
      {busy ? <p class="muted small">{busy}</p> : null}
      {error ? <p class="error small">{error}</p> : null}
    </Dialog>
  );
}

function TokenField() {
  const token = useSelector(githubStore, (s) => s.token);
  const failed = useSelector(githubStore, (s) => !!s.error);
  // Open from the start with a token set, and once something failed for want of one.
  const [startOpen] = useState(!!token);
  return (
    <details open={startOpen || failed}>
      <summary>Access token (for private repositories, and to commit)</summary>
      <p class="muted small">
        A{" "}
        <a
          href="https://github.com/settings/personal-access-tokens/new"
          target="_blank"
          rel="noopener noreferrer"
        >
          fine-grained personal access token
        </a>{" "}
        for the repository, with <b>Contents</b>: read, or read and write to commit, and{" "}
        <b>Pull requests</b>: read and write to open one. It is sent to GitHub only, and forgotten
        when this tab closes.
      </p>
      <input
        type="password"
        autocomplete="off"
        aria-label="GitHub access token"
        placeholder="github_pat_…"
        value={token}
        onInput={(e) => setToken(value(e))}
      />
    </details>
  );
}

/** Its own component: typing re-renders it alone, not the file lists. */
function RepoField() {
  const repo = useSelector(githubStore, (s) => s.repo);
  return (
    <input
      type="text"
      aria-label="Scenario package repository"
      placeholder="owner/name, owner/name@branch, or a GitHub URL"
      spellcheck={false}
      value={repo}
      onInput={(e) => githubStore.set({ repo: value(e) })}
    />
  );
}

function OpenRepo() {
  const listing = useSelector(githubStore, (s) => s.listing);
  const busy = useSelector(githubStore, (s) => s.busy);
  const [showOther, setShowOther] = useState(false);
  return (
    <>
      <h4>Open a scenario</h4>
      <form
        class="github-repo"
        onSubmit={(e) => {
          e.preventDefault();
          void loadRepo();
        }}
      >
        <RepoField />
        <button type="submit" class="primary" disabled={!!busy}>
          List scenarios
        </button>
      </form>
      {listing ? (
        <>
          <p class="muted small">
            <code>
              {listing.repo}@{listing.ref}
              {listing.path ? `/${listing.path}` : ""}
            </code>
            :{" "}
            {listing.documents.length
              ? `${listing.documents.length} scenario document${listing.documents.length === 1 ? "" : "s"}`
              : "no document.yaml, the scenario document of an exported package"}
            {listing.truncated ? " (GitHub listed only a part of this large repository)" : ""}
          </p>
          <FileList files={listing.documents} />
          {listing.otherYaml.length ? (
            <details open={showOther} onToggle={(e) => setShowOther(e.currentTarget.open)}>
              <summary>Other YAML files ({listing.otherYaml.length})</summary>
              {showOther ? <FileList files={listing.otherYaml} /> : null}
            </details>
          ) : null}
        </>
      ) : null}
    </>
  );
}

function FileList(props: { files: RepoFile[] }) {
  const busy = useSelector(githubStore, (s) => s.busy);
  return (
    <ul class="draft-list">
      {props.files.map((f) => (
        <li key={f.path}>
          <button
            type="button"
            class="link grow"
            disabled={!!busy}
            onClick={() => void openFromRepo(f)}
          >
            {f.path}
          </button>
        </li>
      ))}
    </ul>
  );
}

/** A branch name of its own for the scenario's edit. */
function newBranch(): string {
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:]/g, "").replace("T", "-");
  const id = (app.get().doc?.id ?? "").replace(/[^\w-]+/g, "_") || "scenario";
  return `scenario-editor/${id}-${stamp}`;
}

function Commit(props: { source: GitHubSource }) {
  const { source } = props;
  const { token, busy, regenerateError } = useSelector(githubStore, (s) => s);
  const committedHere = useSelector(githubStore, (s) =>
    s.committed && s.committed.draftId === app.get().draft?.id ? s.committed : null,
  );
  const title = useSelector(app, (s) => s.doc?.title || s.doc?.id || "the scenario");
  const committed = source.ref !== source.base;
  const [branch, setBranch] = useState(() => (committed ? source.ref : newBranch()));
  const [message, setMessage] = useState(`Edit ${title}`);
  const [lastMode, setLastMode] = useState<CommitMode>("package");
  const ready = !!token && !busy && !!branch.trim() && !!message.trim();
  const commit = (mode: CommitMode) => {
    setLastMode(mode);
    void commitDraft(branch.trim(), message.trim(), mode);
  };
  const what = committedHere?.what;
  return (
    <>
      <h4>Commit this scenario</h4>
      <p class="muted small">
        <code>{source.path}</code> of{" "}
        <code>
          {source.repo}@{source.ref}
        </code>
      </p>
      <div class="fields">
        <label class="row wide">
          <span class="row-label">Branch (created if it does not exist)</span>
          <input type="text" value={branch} onInput={(e) => setBranch(value(e))} />
        </label>
        <label class="row wide">
          <span class="row-label">Message</span>
          <input type="text" value={message} onInput={(e) => setMessage(value(e))} />
        </label>
      </div>
      <div class="inline wrap">
        <button
          type="button"
          class="primary"
          disabled={!ready}
          title={token ? "" : "Committing needs an access token (below)"}
          onClick={() => commit("package")}
        >
          Commit
        </button>
        <button
          type="button"
          title="Copy the YAML and open the file in GitHub's editor, to paste it there: no token needed"
          onClick={() => void editOnGitHub(source)}
        >
          Copy YAML and edit on GitHub
        </button>
      </div>
      {regenerateError ? (
        <div class="small">
          <p class="error">{regenerateError} Nothing was committed.</p>
          <div class="inline wrap">
            {lastMode === "package" ? (
              <button type="button" disabled={!ready} onClick={() => commit("upgrade")}>
                Commit, and upgrade the package to {FRAMEWORK_VERSION}
              </button>
            ) : null}
            <button type="button" disabled={!ready} onClick={() => commit("document")}>
              Commit the document only
            </button>
          </div>
        </div>
      ) : null}
      {committed ? (
        <div class="inline wrap">
          {committedHere?.pullRequest ? (
            <a href={committedHere.pullRequest} target="_blank" rel="noopener noreferrer">
              The pull request
            </a>
          ) : (
            <button
              type="button"
              disabled={!token || !!busy}
              onClick={() => void pullRequestDraft(message.trim() || `Edit ${title}`)}
            >
              Open a pull request
            </button>
          )}
          <a href={pullRequestUrl(source)} target="_blank" rel="noopener noreferrer">
            Compare on GitHub
          </a>
        </div>
      ) : null}
      {what ? (
        <p class="muted small">
          Committed with {what.changes.length - 1} file
          {what.changes.length === 2 ? "" : "s"} generated from it, exported again on {what.release}
          {what.before && what.before !== what.release ? ` (upgraded from ${what.before})` : ""}.
        </p>
      ) : null}
      <p class="muted small">
        In an exported package, the files generated from the document (its Hydra config, README,
        manifest, ...) are committed with it: the editor exports the package again, in the browser,
        on the release it was exported with.
      </p>
    </>
  );
}

async function editOnGitHub(source: GitHubSource): Promise<void> {
  const out = exportYaml();
  if (!out) return;
  try {
    await navigator.clipboard.writeText(out.text);
  } catch {
    toast("The YAML could not be copied: use Download YAML", "error");
    return;
  }
  toast("YAML copied: replace the file's text with it on GitHub");
  window.open(editUrl(source), "_blank", "noopener");
}
