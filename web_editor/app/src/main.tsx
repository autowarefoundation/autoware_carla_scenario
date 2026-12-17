import { render } from "preact";
import { boot } from "./state/app";
import { App } from "./ui/App";
import "./styles.css";

render(<App />, document.getElementById("app")!);
void boot();
