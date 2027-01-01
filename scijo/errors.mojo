# ===----------------------------------------------------------------------=== #
# SciJo: Typed errors for SciJo operations.
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Typed Errors (`scijo.errors`)
================================
Unified enum-based error types for SciJo operations.

Import `ScijoError` and `ScijoErrorKind` to handle failures by category
at typed `raises ScijoError` boundaries or generic `raises` boundaries.

Exports
-------
- `ScijoErrorKind`: Categories for matching errors.
- `ScijoError`: A typed error carrying a kind, message, and optional location.
"""


enum ScijoErrorKind(Equatable, ImplicitlyCopyable, Writable):
    """Categories of errors that SciJo operations can report."""

    case invalid_argument
    case shape
    case domain
    case numerical
    case convergence
    case singular
    case index

    def write_to(self, mut writer: Some[Writer]):
        """Write the display name of this error kind.

        Args:
            writer: The writer to receive the category label.

        Examples:
        ```mojo
        from scijo.errors import ScijoErrorKind
        print(ScijoErrorKind.shape)  # ShapeError
        ```
        """
        match self:
            case .invalid_argument:
                writer.write("InvalidArgumentError")
            case .shape:
                writer.write("ShapeError")
            case .domain:
                writer.write("DomainError")
            case .numerical:
                writer.write("NumericalError")
            case .convergence:
                writer.write("ConvergenceError")
            case .singular:
                writer.write("SingularMatrixError")
            case .index:
                writer.write("IndexError")


struct ScijoError(Copyable, Movable, Writable):
    """A typed SciJo error with an optional source location."""

    var kind: ScijoErrorKind
    var message: String
    var location: Optional[String]

    def __init__(
        out self,
        kind: ScijoErrorKind,
        message: Some[Writable],
        var location: Optional[String] = None,
    ):
        """Create an error with a category, message, and optional location.

        Args:
            kind: The category for programmatic handling.
            message: The error description.
            location: Where the error occurred, if known.

        Examples:
        ```mojo
        from scijo.errors import ScijoError, ScijoErrorKind
        var err = ScijoError(kind=ScijoErrorKind.shape, message="Invalid shape")
        ```
        """
        self.kind = kind
        self.message = String(message)
        self.location = location^

    @staticmethod
    def invalid_argument(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create an invalid-argument error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ScijoErrorKind.invalid_argument`.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        var err = ScijoError.invalid_argument("maxiter must be positive")
        ```
        """
        return Self(ScijoErrorKind.invalid_argument, message, location^)

    @staticmethod
    def shape(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a shape error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ScijoErrorKind.shape`.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        var err = ScijoError.shape("Matrix must be square")
        ```
        """
        return Self(ScijoErrorKind.shape, message, location^)

    @staticmethod
    def domain(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a domain error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ScijoErrorKind.domain`.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        var err = ScijoError.domain("Matrix entries must be finite")
        ```
        """
        return Self(ScijoErrorKind.domain, message, location^)

    @staticmethod
    def numerical(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a numerical error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ScijoErrorKind.numerical`.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        var err = ScijoError.numerical("Numerical breakdown encountered")
        ```
        """
        return Self(ScijoErrorKind.numerical, message, location^)

    @staticmethod
    def convergence(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a convergence error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ScijoErrorKind.convergence`.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        var err = ScijoError.convergence("Failed to converge within maxiter")
        ```
        """
        return Self(ScijoErrorKind.convergence, message, location^)

    @staticmethod
    def singular(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create a singular-matrix error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ScijoErrorKind.singular`.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        var err = ScijoError.singular("Matrix is singular")
        ```
        """
        return Self(ScijoErrorKind.singular, message, location^)

    @staticmethod
    def index(
        message: Some[Writable], var location: Optional[String] = None
    ) -> Self:
        """Create an index error.

        Args:
            message: The error description.
            location: Where the error occurred, if known.

        Returns:
            An error of kind `ScijoErrorKind.index`.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        var err = ScijoError.index("Pivot index out of bounds")
        ```
        """
        return Self(ScijoErrorKind.index, message, location^)

    def write_to(self, mut writer: Some[Writer]):
        """Write the error label, message, and optional location.

        Args:
            writer: The writer to receive the error description.

        Examples:
        ```mojo
        from scijo.errors import ScijoError
        print(ScijoError.shape("Matrix must be square", "solve"))
        ```
        """
        writer.write(self.kind, ": ", self.message)
        if self.location:
            writer.write(" [at ", self.location.value(), "]")
