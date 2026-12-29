import { render } from "preact";
import { openPackageLink, packageLink } from "./github/session";
import { boot } from "./state/app";
import { App } from "./ui/App";
import "./styles.css";

/** Open the package the URL names, or what `boot` opens. */
async function start(): Promise<void> {
  const link = packageLink(location.search);
  if (link) {
    // Once: a reload is for the drafts, not for the package again.
    const url = new URL(location.href);
    url.searchParams.delete("package");
    history.replaceState(null, "", url);
    if (await openPackageLink(link)) return;
  }
  await boot();
}

render(<App />, document.getElementById("app")!);
void start();
