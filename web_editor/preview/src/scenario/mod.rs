//! The ScenarioDocument interpreter (web_editor/DESIGN.md, "What the
//! preview simulates").

pub mod conditions;
pub mod doc;
pub mod expr;
pub mod frame;
pub mod lanes;
pub mod primitives;
pub mod sim;

pub use doc::PreviewInput;
pub use frame::Frame;
pub use sim::Sim;
