// rom_sync.sv
// Read-only memory with a SYNCHRONOUS (clocked) read: 1 cycle of latency.
//
//     cycle N   : you put an address on `addr`
//     cycle N+1 : `data` holds mem[addr]
//
// Contents are loaded from a .mem file (one hex value per line) by $readmemh.
// Vivado synthesis also runs this initial block, so the file becomes the
// ROM's power-up contents in the bitstream.
//
// The clocked read is what lets Vivado map this onto block RAM (BRAM):
// BRAM has a register on its read port, so it can't return data in the same
// cycle. Large ROMs (like the 5653 x 64 weight ROM) go to BRAM; small ones
// (like the 31 x 256 bias ROM) Vivado may build from LUTs instead.

`timescale 1ns/1ps

module rom_sync #(
    parameter int WIDTH     = 8,
    parameter int DEPTH     = 256,
    parameter     INIT_FILE = ""          // path to the .mem file
) (
    input  logic                     clk,
    input  logic [$clog2(DEPTH)-1:0] addr,
    output logic [WIDTH-1:0]         data
);

    logic [WIDTH-1:0] mem [0:DEPTH-1];

    initial begin
        if (INIT_FILE != "")
            $readmemh(INIT_FILE, mem);
    end

    always_ff @(posedge clk)
        data <= mem[addr];

endmodule
