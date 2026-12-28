import java.util.*;

public class BalanceChecks {
    public static void main(String[] args) {
        List<List<Forest.Sample>> groups=new ArrayList<>();
        for(int i=0;i<4;i++) groups.add(List.of(new Forest.Sample(new double[10],i)));
        int[] counts=new int[4];
        for(var row:new Forest().balancedBag(groups,6000)) counts[row.label()]++;
        if(!Arrays.equals(counts,new int[]{1500,1500,1500,1500})) throw new AssertionError();
        int[][] matrix={{25406,7,128,198},{3086,2,37,61},{2147,2,126,66},{1338,2,0,559}};
        if(!Arrays.equals(BalanceStudy.damageCounts(matrix),new int[]{855,333,6571,25406}))
            throw new AssertionError();
        System.out.println("PASS equal sampling and M5 damage counts");
    }
}
