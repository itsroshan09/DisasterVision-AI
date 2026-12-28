import java.io.*;

public class BenchmarkChecks {
    public static void main(String[] args) {
        var sink=new PrintWriter(Writer.nullWriter());
        var majority=Benchmark.score("majority",new int[][]{
            {25739,0,0,0},{3186,0,0,0},{2341,0,0,0},{1899,0,0,0}},sink);
        if(Math.abs(majority.macroF1()-0.21848261578)>1e-9 ||
           majority.accuracy()!=25739.0/33165 || majority.balancedAccuracy()!=0.25)
            throw new AssertionError(majority);
        var perfect=Benchmark.score("perfect",new int[][]{
            {1,0,0,0},{0,2,0,0},{0,0,3,0},{0,0,0,4}},sink);
        if(!perfect.equals(new Benchmark.Scores(1,1,1))) throw new AssertionError(perfect);
        System.out.println("PASS majority and perfect classifiers");
    }
}
