# ===----------------------------------------------------------------------=== #
# SciJo: Structured errors
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Structured failures for SciJo operations.

A typed `raises` declaration preserves the individual fields. The text also
includes the category and operation for callers handling a generic error.
"""


@fieldwise_init
struct _SciJoError[kind: StaticString](Copyable, Movable, Writable):
    """Context for an invalid input or failed numerical operation."""

    var operation: String
    """Name of the operation that detected the failure."""
    var argument: String
    """Input or intermediate quantity that failed the check."""
    var actual: String
    """Observed value or shape."""
    var expected: String
    """Constraint the value or shape must satisfy."""

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "SciJo [",
            self.operation,
            "]: ",
            Self.kind,
            ": ",
            self.argument,
            " expected ",
            self.expected,
            ", got ",
            self.actual,
        )


comptime InvalidArgumentError = _SciJoError["InvalidArgumentError"]
"""A supplied argument violates an API constraint."""
comptime ShapeError = _SciJoError["ShapeError"]
"""An array has an incompatible shape."""
comptime DomainError = _SciJoError["DomainError"]
"""A value lies outside the mathematical domain of an operation."""
comptime NumericalError = _SciJoError["NumericalError"]
"""A numerical operation could not produce a usable result."""
